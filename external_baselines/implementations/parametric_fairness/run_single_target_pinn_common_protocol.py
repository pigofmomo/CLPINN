#!/usr/bin/env python3
"""Train coordinate-only PINNs from random initialization on fixed unseen targets.

This runner is the common-protocol standard PINN baseline requested for the
revision.  Every target gets an independent coordinate-only network.  The PDE
data object, sampling counts, hard constraints, reference truth and evaluation
grid are reused from the current parameterized case module, while the network
never receives the PDE parameter as an input feature.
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
import torch

import cl_pinn as dde
import cl_pinn.config as cfg
from cl_pinn.experiment_config import configure_model_from_global_config, reset_global_config

from run_p2inn_four_pde import CASES


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINTS = [0, 25, 50, 100, 250, 500, 1000, 2000, 5000]
TARGETS = {
    "burgers": [[0.11], [0.21], [0.41], [0.61], [0.81]],
    "allen_cahn": [[0.03, 4.5], [0.01, 5.0], [0.004, 4.5]],
    "kovasznay": [[415.0], [400.0], [365.0]],
    "poisson": [
        [1.6, 4.0, 6.0, 11.0],
        [2.0, 3.2, 10.0, 11.0],
        [1.0, 3.4, 9.0, 7.0],
    ],
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--physical-gpu", type=int)
    parser.add_argument("--max-steps", type=int, default=5000, choices=CHECKPOINTS[1:])
    parser.add_argument("--learning-rate", type=float, default=1e-3)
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
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    reset_global_config()
    cfg.random_seed = seed
    cfg.set_random_seed(seed)


def build_coordinate_only_model(module, spec: dict, config: dict, target: np.ndarray, seed: int, device):
    set_seed(seed)
    parameterized = module.get_model(
        dict(config),
        x_params_fixed=target[None, :].astype(np.float32),
        param_selected_strategy="uniform",
        max_replay_num_params=None,
    )
    coord_dim = int(spec["coord_dim"])
    net = dde.nn.FNN(
        [coord_dim] + list(config["layers"]) + [int(spec["output_dim"])],
        "sin",
        "Glorot normal",
    )
    source_feature_transform = parameterized.net._input_transform
    if source_feature_transform is not None:
        net.apply_feature_transform(
            lambda inputs: source_feature_transform(inputs)[:, :coord_dim]
        )
    else:
        net.apply_feature_transform(lambda inputs: inputs[:, :coord_dim])
    if parameterized.net._output_transform is not None:
        net.apply_output_transform(parameterized.net._output_transform)
    model = dde.ParamModel(parameterized.data, net)
    configure_model_from_global_config(model)
    model.net.to(device)
    return model


def metrics(module, spec: dict, model, target: np.ndarray) -> dict[str, float]:
    evaluated = module.evaluate_param(
        model, target, ["mse", "l2 relative error", "max absolute error"]
    )[0]
    parameter_dim = len(spec["parameter_columns"])
    values = np.asarray(evaluated[parameter_dim:], dtype=float)
    row = {
        name: float(value)
        for name, value in zip(spec["metric_columns"], values, strict=True)
    }
    if len(spec["l2_columns"]) == 1:
        row["target_macro_relative_l2"] = row[spec["l2_columns"][0]]
        row["target_macro_mse"] = row[spec["mse_columns"][0]]
    else:
        row["target_macro_relative_l2"] = float(
            np.mean([row[name] for name in spec["l2_columns"]])
        )
        row["target_macro_mse"] = float(
            np.mean([row[name] for name in spec["mse_columns"]])
        )
    row["finite"] = bool(np.all(np.isfinite(list(row.values()))))
    return row


def main() -> int:
    args = arguments()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)

    base_spec = CASES[args.case]
    spec = dict(base_spec)
    if args.case == "kovasznay":
        spec["mse_columns"] = ["mse_u", "mse_v", "mse_p"]
        spec["l2_columns"] = ["relative_l2_u", "relative_l2_v", "relative_l2_p"]
    else:
        spec["mse_columns"] = ["mse"]
        spec["l2_columns"] = ["relative_l2"]
    module = importlib.import_module(str(spec["module"]))
    config = dict(spec["config"])
    config.update(
        {
            "num_params": 1,
            "regularize": False,
            "reference_eval_enabled": False,
            "replay_sample_mode": "legacy_sparse",
        }
    )
    targets = TARGETS[args.case]
    checkpoints = [step for step in CHECKPOINTS if step <= args.max_steps]
    if args.smoke:
        config["num_domain"] = min(int(config["num_domain"]), 64)
        if "num_boundary" in config:
            config["num_boundary"] = min(int(config["num_boundary"]), 16)
        if "num_initial" in config:
            config["num_initial"] = min(int(config["num_initial"]), 16)
        targets = targets[:1]
        checkpoints = [0, 1, 2]

    provenance = {
        "method": "standard single-target coordinate-only PINN from random initialization",
        "case": args.case,
        "seed": args.seed,
        "precision": "FP32",
        "device": args.device,
        "physical_gpu": args.physical_gpu,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "targets": targets,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "checkpoints": checkpoints,
        "network": {
            "coordinate_input_dim": spec["coord_dim"],
            "hidden_layers": config["layers"],
            "output_dim": spec["output_dim"],
            "activation": "sin",
            "parameter_input_disabled": True,
        },
        "sampling_config": config,
        "seed_rule": "same run seed resets initialization and collocation sampling for every fixed target",
        "selection_rule": "fixed unseen targets declared in 整体修改要求.md; no target or endpoint selection",
        "source_sha256": {
            "runner": sha256(Path(__file__).resolve()),
            "case_module": sha256(Path(module.__file__).resolve()),
        },
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    curve_rows: list[dict[str, object]] = []
    resource_rows: list[dict[str, object]] = []
    status = {"state": "running", "completed_targets": 0, "target_count": len(targets)}
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    for target_index, target_values in enumerate(targets):
        target = np.asarray(target_values, dtype=np.float32)
        model = build_coordinate_only_model(module, spec, config, target, args.seed, device)
        trainable_parameters = int(sum(value.numel() for value in model.net.parameters()))
        actual_rows = int(model.data.train_x.shape[0])
        loss_weights = [1, 1, 5] if args.case == "burgers" else None
        model.compile("adam", lr=args.learning_rate, loss_weights=loss_weights)
        target_rows: list[dict[str, object]] = []
        cumulative_seconds = 0.0
        peak_training_memory = 0
        previous = 0

        initial = metrics(module, spec, model, target)
        target_rows.append(
            {
                "case": args.case,
                "seed": args.seed,
                "target_index": target_index,
                "parameter": json.dumps(target_values),
                "step": 0,
                "cumulative_train_seconds": 0.0,
                "point_exposure": 0,
                **initial,
            }
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        for step in checkpoints[1:]:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            model.train(iterations=step - previous, display_every=step - previous)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            cumulative_seconds += time.perf_counter() - started
            if torch.cuda.is_available():
                peak_training_memory = max(
                    peak_training_memory, int(torch.cuda.max_memory_allocated())
                )
            measured = metrics(module, spec, model, target)
            target_rows.append(
                {
                    "case": args.case,
                    "seed": args.seed,
                    "target_index": target_index,
                    "parameter": json.dumps(target_values),
                    "step": step,
                    "cumulative_train_seconds": cumulative_seconds,
                    "point_exposure": step * actual_rows,
                    **measured,
                }
            )
            previous = step
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        target_dir = output / f"target_{target_index}"
        target_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.net.state_dict(), target_dir / "final_model.pt")
        curve_rows.extend(target_rows)
        resource_rows.append(
            {
                "case": args.case,
                "seed": args.seed,
                "target_index": target_index,
                "parameter": json.dumps(target_values),
                "trainable_parameters": trainable_parameters,
                "actual_training_rows": actual_rows,
                "max_steps": checkpoints[-1],
                "point_exposure": checkpoints[-1] * actual_rows,
                "cuda_synchronized_train_seconds": cumulative_seconds,
                "peak_training_memory_bytes": peak_training_memory,
                "finite_final": target_rows[-1]["finite"],
            }
        )
        write_csv(output / "curves.csv", curve_rows)
        write_csv(output / "resources.csv", resource_rows)
        status.update(
            {
                "completed_targets": target_index + 1,
                "last_target": target_values,
                "state": "running" if target_index + 1 < len(targets) else "completed",
            }
        )
        (output / "status.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(status, ensure_ascii=False), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
