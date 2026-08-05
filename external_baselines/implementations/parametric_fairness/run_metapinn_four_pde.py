#!/usr/bin/env python3
"""Penwarden-style Meta-PINN weight surrogates on four PINN_cl PDE cases.

This is a common-protocol mechanism adaptation, not an official reproduction
on these four equations.  One-dimensional cases use the existing natural
cubic weight spline; multi-dimensional cases use the RBF weight surrogate
already studied by Penwarden et al.  All support PINNs start from one trained
center checkpoint so flattened weight coordinates remain aligned.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import qmc
import torch

import cl_pinn.config as cfg
from cl_pinn.experiment_config import reset_global_config

from run_p2inn_four_pde import CASES

META_ROOT = Path(__file__).resolve().parents[1] / "metapinn_reproduction"
import sys

sys.path.insert(0, str(META_ROOT))

from metapinn.model import flatten_parameters, load_flat_parameters  # noqa: E402
from metapinn.surrogate import WeightRBF, WeightSpline  # noqa: E402


TEST_TARGETS = {
    "burgers": [[0.11], [0.21], [0.41], [0.61], [0.81]],
    "allen_cahn": [[0.03, 4.5], [0.01, 5.0], [0.004, 4.5]],
    "kovasznay": [[415.0], [400.0], [365.0]],
    "poisson": [[1.6, 4.0, 6.0, 11.0], [2.0, 3.2, 10.0, 11.0], [1.0, 3.4, 9.0, 7.0]],
}

BOUNDS = {
    "burgers": ([0.01], [1.0]),
    "allen_cahn": ([0.001, 3.0], [0.1, 5.0]),
    "kovasznay": ([5.0], [500.0]),
    "poisson": ([1.0, 3.0, 5.0, 5.0], [2.0, 4.0, 10.0, 15.0]),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--support-count", type=int, default=16)
    parser.add_argument("--center-adam-steps", type=int, default=5000)
    parser.add_argument("--center-lbfgs-steps", type=int, default=500)
    parser.add_argument("--support-adam-steps", type=int, default=3000)
    parser.add_argument("--support-lbfgs-steps", type=int, default=300)
    parser.add_argument("--adapt-adam-steps", type=int, default=500)
    parser.add_argument("--adapt-lbfgs-steps", type=int, default=100)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    reset_global_config()
    cfg.random_seed = seed
    cfg.set_random_seed(seed)


def build_model(
    module: object,
    config: dict[str, object],
    parameter: np.ndarray,
    seed: int,
    device: torch.device,
):
    set_seed(seed)
    model = module.get_model(
        dict(config),
        x_params_fixed=np.asarray(parameter, dtype=np.float32)[None, :],
        param_selected_strategy="uniform",
        max_replay_num_params=None,
    )
    model.net.to(device)
    return model


def train_stage(
    model: object,
    *,
    adam_steps: int,
    lbfgs_steps: int,
    adam_lr: float,
) -> float:
    started = time.perf_counter()
    if adam_steps > 0:
        model.compile("adam", lr=adam_lr)
        model.train(iterations=adam_steps, display_every=max(adam_steps, 1))
    if lbfgs_steps > 0:
        model.compile("L-BFGS-B")
        model.train(iterations=lbfgs_steps, display_every=max(lbfgs_steps, 1))
    return time.perf_counter() - started


def metric_row(
    module: object,
    spec: dict[str, object],
    model: object,
    parameter: np.ndarray,
) -> dict[str, float]:
    evaluated = module.evaluate_param(
        model,
        parameter,
        ["mse", "l2 relative error", "max absolute error"],
    )[0]
    parameter_dim = len(spec["parameter_columns"])
    values = np.asarray(evaluated, dtype=float)
    return {
        name: float(value)
        for name, value in zip(
            spec["metric_columns"], values[parameter_dim:], strict=True
        )
    }


def support_parameters(
    lower: np.ndarray,
    upper: np.ndarray,
    count: int,
    seed: int,
) -> np.ndarray:
    if count < lower.size + 1:
        raise ValueError("support count must be at least parameter dimension + 1")
    sampler = qmc.LatinHypercube(d=lower.size, seed=seed)
    return qmc.scale(sampler.random(count), lower, upper)


def main() -> int:
    args = arguments()
    spec = CASES[args.case]
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)
    module = importlib.import_module(str(spec["module"]))
    config = dict(spec["config"])
    config["reference_eval_enabled"] = False
    config["regularize"] = False
    config["num_params"] = 1
    targets = np.asarray(TEST_TARGETS[args.case], dtype=np.float64)
    lower = np.asarray(BOUNDS[args.case][0], dtype=np.float64)
    upper = np.asarray(BOUNDS[args.case][1], dtype=np.float64)

    if args.smoke:
        config["num_domain"] = min(int(config["num_domain"]), 64)
        if "num_boundary" in config:
            config["num_boundary"] = min(int(config["num_boundary"]), 16)
        if "num_initial" in config:
            config["num_initial"] = min(int(config["num_initial"]), 16)
        args.support_count = max(lower.size + 1, 3)
        args.center_adam_steps = 2
        args.center_lbfgs_steps = 0
        args.support_adam_steps = 2
        args.support_lbfgs_steps = 0
        args.adapt_adam_steps = 2
        args.adapt_lbfgs_steps = 0
        targets = targets[:1]

    center = 0.5 * (lower + upper)
    supports = support_parameters(
        lower, upper, args.support_count, args.seed + 100
    )

    print(f"[1/3] train center {center.tolist()}", flush=True)
    center_model = build_model(
        module, config, center, args.seed + 10, device
    )
    center_seconds = train_stage(
        center_model,
        adam_steps=args.center_adam_steps,
        lbfgs_steps=args.center_lbfgs_steps,
        adam_lr=args.adam_lr,
    )
    center_vector = flatten_parameters(center_model.net)
    torch.save(center_model.net.state_dict(), output / "center.pt")

    print(f"[2/3] train {len(supports)} aligned supports", flush=True)
    support_vectors: list[np.ndarray] = []
    support_seconds = 0.0
    for index, parameter in enumerate(supports):
        print(f"support {index + 1}/{len(supports)} {parameter.tolist()}", flush=True)
        model = build_model(
            module, config, parameter, args.seed + 1000 + index, device
        )
        load_flat_parameters(model.net, center_vector)
        support_seconds += train_stage(
            model,
            adam_steps=args.support_adam_steps,
            lbfgs_steps=args.support_lbfgs_steps,
            adam_lr=args.adam_lr,
        )
        support_vectors.append(flatten_parameters(model.net))
    support_matrix = np.stack(support_vectors)
    np.savez(
        output / "support.npz",
        parameters=supports,
        weights=support_matrix,
        lower=lower,
        upper=upper,
    )
    if lower.size == 1:
        surrogate = WeightSpline(supports[:, 0], support_matrix)
        surrogate_name = "natural_cubic_spline"
    else:
        surrogate = WeightRBF(
            supports,
            support_matrix,
            lower=lower,
            upper=upper,
            kernel="thin_plate_spline",
            smoothing=1e-10,
        )
        surrogate_name = "thin_plate_spline_RBF_degree1"

    print(f"[3/3] adapt fixed unseen targets", flush=True)
    curve_rows: list[dict[str, object]] = []
    final_rows: list[dict[str, object]] = []
    checkpoints = sorted(
        set([0, 25, 50, 100, 250, args.adapt_adam_steps])
    )
    checkpoints = [
        step for step in checkpoints if 0 <= step <= args.adapt_adam_steps
    ]
    for target_index, parameter in enumerate(targets):
        if lower.size == 1:
            meta_vector = surrogate(float(parameter[0]))
        else:
            meta_vector = surrogate(parameter)
        initial_vectors = {
            "random": None,
            "center": center_vector,
            "meta": meta_vector,
        }
        for method, vector in initial_vectors.items():
            task_seed = args.seed + 10000 + target_index
            model = build_model(module, config, parameter, task_seed, device)
            if vector is not None:
                load_flat_parameters(model.net, vector)
            cumulative_seconds = 0.0
            previous = 0
            if args.adapt_adam_steps > 0:
                model.compile("adam", lr=args.adam_lr)
            for step in checkpoints:
                if step > previous:
                    started = time.perf_counter()
                    model.train(
                        iterations=step - previous,
                        display_every=max(step - previous, 1),
                    )
                    cumulative_seconds += time.perf_counter() - started
                metrics = metric_row(module, spec, model, parameter)
                curve_rows.append(
                    {
                        "case": args.case,
                        "seed": args.seed,
                        "target_index": target_index,
                        "parameter": json.dumps(parameter.tolist()),
                        "method": method,
                        "optimizer": "adam",
                        "step": step,
                        "cumulative_adapt_seconds": cumulative_seconds,
                        **metrics,
                    }
                )
                previous = step
            if args.adapt_lbfgs_steps > 0:
                model.compile("L-BFGS-B")
                started = time.perf_counter()
                model.train(
                    iterations=args.adapt_lbfgs_steps,
                    display_every=max(args.adapt_lbfgs_steps, 1),
                )
                cumulative_seconds += time.perf_counter() - started
                metrics = metric_row(module, spec, model, parameter)
                curve_rows.append(
                    {
                        "case": args.case,
                        "seed": args.seed,
                        "target_index": target_index,
                        "parameter": json.dumps(parameter.tolist()),
                        "method": method,
                        "optimizer": "lbfgs",
                        "step": args.adapt_adam_steps + args.adapt_lbfgs_steps,
                        "cumulative_adapt_seconds": cumulative_seconds,
                        **metrics,
                    }
                )
            final_rows.append(
                {
                    "case": args.case,
                    "seed": args.seed,
                    "target_index": target_index,
                    "parameter": json.dumps(parameter.tolist()),
                    "method": method,
                    "adapt_seconds": cumulative_seconds,
                    **metrics,
                }
            )
            torch.save(
                model.net.state_dict(),
                output / f"target_{target_index}_{method}.pt",
            )

    write_csv(output / "curves.csv", curve_rows)
    write_csv(output / "summary.csv", final_rows)
    aggregates = {}
    for method in ("random", "center", "meta"):
        selected = [row for row in final_rows if row["method"] == method]
        aggregates[method] = {
            metric: {
                "mean": float(np.mean([row[metric] for row in selected])),
                "std": float(np.std([row[metric] for row in selected])),
            }
            for metric in spec["metric_columns"]
        }
        aggregates[method]["mean_adapt_seconds"] = float(
            np.mean([row["adapt_seconds"] for row in selected])
        )

    summary = {
        "status": "completed",
        "method": "Penwarden-style model-aware Meta-PINN mechanism adaptation",
        "official_four_pde_reproduction": False,
        "case": args.case,
        "seed": args.seed,
        "device": args.device,
        "surrogate": surrogate_name,
        "support_count": len(supports),
        "support_parameters": supports.tolist(),
        "center_parameter": center.tolist(),
        "test_targets": targets.tolist(),
        "config": config,
        "budgets": {
            "center_adam_steps": args.center_adam_steps,
            "center_lbfgs_steps": args.center_lbfgs_steps,
            "support_adam_steps": args.support_adam_steps,
            "support_lbfgs_steps": args.support_lbfgs_steps,
            "adapt_adam_steps": args.adapt_adam_steps,
            "adapt_lbfgs_steps": args.adapt_lbfgs_steps,
        },
        "resources": {
            "center_seconds": center_seconds,
            "support_seconds": support_seconds,
            "offline_seconds": center_seconds + support_seconds,
        },
        "aggregates": aggregates,
        "quality_checks": {
            "all_metrics_finite": bool(
                all(
                    np.isfinite(float(row[metric]))
                    for row in final_rows
                    for metric in spec["metric_columns"]
                )
            ),
            "fixed_targets_shared_across_seeds": True,
            "aligned_support_initialization": "all supports start from center.pt",
            "reference_solution_used_for_training": False,
        },
        "source_sha256": {
            "runner": sha256(Path(__file__).resolve()),
            "case_module": sha256(Path(module.__file__).resolve()),
        },
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
