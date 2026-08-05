#!/usr/bin/env python3
"""Measure rapid residual-head fine-tuning curves from current ACR checkpoints."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import cl_pinn.config as cfg
from cl_pinn.experiment_config import reset_global_config
from cl_pinn.training import FinetuneModel


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CASES = {
    "burgers": {
        "module": "cl_pinn.experiments.param_pde.Burgers.Burgers_param",
        "run_dir": (
            "results/runs/tuning_and_diagnostics/nightly_20260723/"
            "burgers_acr_full_uniform_prior_fullbudget_ls0p25_cov0p5_seed0_gpu/"
            "multi_params/active_cl_replay/run_0_seed_0"
        ),
        "parameter_dim": 1,
        "output_dim": 1,
        "hidden_dim": 50,
        "metric_names": ["mse", "relative_l2", "max_absolute_error", "mean_residual"],
        "l2_metric_indices": [1],
    },
    "allen_cahn": {
        "module": "cl_pinn.experiments.param_pde.Allen-Cahn.Allen_Cahn_param",
        "run_dir": (
            "results/runs/main_results/allen_cahn/formal_refresh_20260723/"
            "allen_cahn_acr_current_seed0/multi_params/active_cl_replay/run_0_seed_0"
        ),
        "parameter_dim": 2,
        "output_dim": 1,
        "hidden_dim": 50,
        "metric_names": ["mse", "relative_l2", "max_absolute_error", "mean_residual"],
        "l2_metric_indices": [1],
    },
    "kovasznay": {
        "module": "cl_pinn.experiments.param_pde.Kovasznay.Kovasznay_flow_param",
        "run_dir": (
            "results/runs/main_results/kovasznay/overnight_20260724/formal_seed0_retry1/"
            "kovasznay_acr_seed0/multi_params/active_cl_replay/run_0_seed_0"
        ),
        "parameter_dim": 1,
        "output_dim": 3,
        "hidden_dim": 50,
        "metric_names": [
            "mse_u",
            "mse_v",
            "mse_p",
            "relative_l2_u",
            "relative_l2_v",
            "relative_l2_p",
            "max_absolute_error_u",
            "max_absolute_error_v",
            "max_absolute_error_p",
            "mean_residual",
        ],
        "l2_metric_indices": [3, 4, 5],
    },
    "poisson": {
        "module": "cl_pinn.experiments.param_pde.Poisson.poisson2d_param",
        "run_dir": (
            "results/runs/main_results/poisson_boltzmann/overnight_20260724/formal_seed0_retry1/"
            "poisson_acr_seed0/multi_params/active_cl_replay/run_0_seed_0"
        ),
        "parameter_dim": 4,
        "output_dim": 1,
        "hidden_dim": 30,
        "metric_names": ["mse", "relative_l2", "max_absolute_error", "mean_residual"],
        "l2_metric_indices": [1],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--source-run",
        help=(
            "Optional explicit CL-PINN run directory. Defaults to the "
            "case-specific seed0 run registered in this script."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, nargs="+", default=[25, 50, 100, 250, 500])
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--difficulty-quantiles", type=float, nargs="+", default=[0.25, 0.5, 0.9]
    )
    parser.add_argument(
        "--targets-json",
        help=(
            "Optional JSON list of explicit parameter vectors. When provided, "
            "these replace difficulty-quantile target selection."
        ),
    )
    return parser.parse_args()


def checkpoint(run_dir: Path) -> Path:
    paths = sorted(run_dir.glob("model-*.pt"))
    if not paths:
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    return paths[-1]


def trained_parameters(run_dir: Path) -> np.ndarray:
    payload = json.loads((run_dir / "parameter_set.json").read_text(encoding="utf-8"))
    return np.asarray(payload["parameters"], dtype=float)


def select_targets(
    run_dir: Path,
    parameter_dim: int,
    l2_metric_indices: list[int],
    quantiles: list[float],
) -> list[list[float]]:
    data = np.loadtxt(run_dir / "test_errors.txt")
    data = data[:-1]
    params = data[:, :parameter_dim]
    metrics = data[:, parameter_dim:]
    score = np.mean(metrics[:, l2_metric_indices], axis=1)
    trained = trained_parameters(run_dir)
    unseen_mask = np.ones(len(params), dtype=bool)
    for index, parameter in enumerate(params):
        unseen_mask[index] = not np.any(
            np.all(np.isclose(trained, parameter[None, :], rtol=1e-5, atol=1e-5), axis=1)
        )
    params = params[unseen_mask]
    score = score[unseen_mask]
    order = np.argsort(score)
    chosen = []
    for quantile in quantiles:
        if not 0 <= quantile <= 1:
            raise ValueError("difficulty quantiles must lie in [0,1]")
        position = int(round(quantile * (len(order) - 1)))
        value = params[order[position]].tolist()
        if value not in chosen:
            chosen.append(value)
    return chosen


def metric_row(module, model, parameter: np.ndarray, spec: dict) -> dict[str, float]:
    evaluated = module.evaluate_param(
        model,
        parameter,
        ["mse", "l2 relative error", "max absolute error"],
    )[0]
    metrics = evaluated[int(spec["parameter_dim"]) :]
    return {
        name: float(value)
        for name, value in zip(spec["metric_names"], metrics)
    }


def main() -> int:
    args = parse_args()
    if sorted(set(args.steps)) != args.steps or args.steps[0] <= 0:
        raise ValueError("--steps must be unique, positive and increasing")
    spec = CASES[args.case]
    source_run = (
        Path(args.source_run).resolve()
        if args.source_run
        else PROJECT_ROOT / str(spec["run_dir"])
    )
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    if args.targets_json:
        targets = json.loads(args.targets_json)
        if (
            not isinstance(targets, list)
            or not targets
            or any(
                not isinstance(values, list)
                or len(values) != int(spec["parameter_dim"])
                for values in targets
            )
        ):
            raise ValueError(
                "--targets-json must be a non-empty list of parameter vectors "
                f"with dimension {spec['parameter_dim']}"
            )
        targets = [[float(value) for value in values] for values in targets]
        target_selection = {
            "pool": "explicit parameter list supplied by --targets-json",
            "difficulty_metric": None,
            "quantiles": None,
            "targets": targets,
        }
    else:
        targets = select_targets(
            source_run,
            int(spec["parameter_dim"]),
            list(spec["l2_metric_indices"]),
            args.difficulty_quantiles,
        )
        target_selection = {
            "pool": "parameters not present in source parameter_set.json",
            "difficulty_metric": "macro relative L2 from source zero-shot test_errors",
            "quantiles": args.difficulty_quantiles,
            "targets": targets,
        }
    config = json.loads((source_run / "config.json").read_text(encoding="utf-8"))
    module = importlib.import_module(str(spec["module"]))
    source_checkpoint = checkpoint(source_run)
    curve_rows: list[dict[str, object]] = []
    resource_rows: list[dict[str, object]] = []

    for target_index, target_values in enumerate(targets):
        reset_global_config()
        cfg.random_seed = args.seed
        cfg.set_random_seed(args.seed)
        parameter = np.asarray(target_values, dtype=np.float32)
        base_model = module.get_model(
            config,
            x_params_fixed=None,
            param_selected_strategy="uniform",
            max_replay_num_params=None,
        )
        base_model.restore(str(source_checkpoint))
        zero_shot = metric_row(module, base_model, parameter, spec)
        curve_rows.append(
            {
                "case": args.case,
                "target_index": target_index,
                "parameter": json.dumps(target_values),
                "step": 0,
                "cumulative_adapt_seconds": 0.0,
                **zero_shot,
            }
        )

        finetune = FinetuneModel(
            base_model,
            [
                int(spec["hidden_dim"]),
                max(12, int(spec["hidden_dim"]) // 2),
                int(spec["output_dim"]),
            ],
        )
        # Preserve the pretrained zero-shot prediction exactly at step 0.
        with torch.no_grad():
            finetune.net.linears[-1].weight.zero_()
            finetune.net.linears[-1].bias.zero_()
        trainable_parameters = sum(
            value.numel() for value in finetune.net.get_trainable_parameters()
        )
        finetune.compile(
            "adam", lr=args.learning_rate, finetune_param=parameter[None, :]
        )
        cumulative_seconds = 0.0
        previous_step = 0
        for target_step in args.steps:
            started = time.perf_counter()
            finetune.train(iterations=target_step - previous_step)
            cumulative_seconds += time.perf_counter() - started
            metrics = metric_row(module, finetune, parameter, spec)
            curve_rows.append(
                {
                    "case": args.case,
                    "target_index": target_index,
                    "parameter": json.dumps(target_values),
                    "step": target_step,
                    "cumulative_adapt_seconds": cumulative_seconds,
                    **metrics,
                }
            )
            previous_step = target_step
        target_dir = output / f"target_{target_index}"
        target_dir.mkdir(parents=True, exist_ok=True)
        finetune.save(str(target_dir / "model"))
        resource_rows.append(
            {
                "target_index": target_index,
                "parameter": target_values,
                "trainable_finetune_parameters": trainable_parameters,
                "frozen_base_parameters": sum(
                    value.numel() for value in base_model.net.parameters()
                ),
                "total_adapt_seconds": cumulative_seconds,
            }
        )

    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)
    summary = {
        "method": "CL-PINN ACR frozen-base residual-head fine-tuning",
        "case": args.case,
        "seed": args.seed,
        "source_run": (
            str(source_run.relative_to(PROJECT_ROOT))
            if source_run.is_relative_to(PROJECT_ROOT)
            else str(source_run)
        ),
        "source_checkpoint": (
            str(source_checkpoint.relative_to(PROJECT_ROOT))
            if source_checkpoint.is_relative_to(PROJECT_ROOT)
            else str(source_checkpoint)
        ),
        "target_selection": target_selection,
        "adaptation": {
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "checkpoints": args.steps,
            "base_network_frozen": True,
            "residual_head_zero_output_initialization": True,
        },
        "resources": resource_rows,
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
