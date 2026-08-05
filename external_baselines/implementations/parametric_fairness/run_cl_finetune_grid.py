#!/usr/bin/env python3
"""Evaluate frozen-base residual-head fine-tuning over a parameter grid.

This runner is deliberately restartable.  It writes one target at a time and
does not save per-target model checkpoints unless explicitly requested.  The
adaptation clock includes only optimizer iterations; model loading and metric
evaluation are recorded separately as end-to-end pipeline time.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import cl_pinn.config as cfg
from cl_pinn.experiment_config import reset_global_config
from cl_pinn.training import FinetuneModel

from run_cl_finetune_curve import (
    CASES,
    PROJECT_ROOT,
    checkpoint,
    metric_row,
    trained_parameters,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--head-width",
        type=int,
        help="Width of the single hidden layer in the residual head.",
    )
    parser.add_argument(
        "--targets-json",
        help="Optional explicit JSON list of parameter vectors.",
    )
    parser.add_argument(
        "--include-trained",
        action="store_true",
        help="Use the full test grid instead of strictly unseen grid points.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional deterministic prefix limit, intended only for gate runs.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Inclusive deterministic index into the selected test-target list.",
    )
    parser.add_argument(
        "--stop-index",
        type=int,
        help="Exclusive deterministic index into the selected test-target list.",
    )
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help=(
            "Save zero-shot and final field-comparison panels for each target. "
            "Intended for a small, predeclared representative-target run."
        ),
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def all_grid_targets(
    run_dir: Path,
    parameter_dim: int,
    include_trained: bool,
) -> list[list[float]]:
    data = np.loadtxt(run_dir / "test_errors.txt")
    params = data[:-1, :parameter_dim]
    if not include_trained:
        trained = trained_parameters(run_dir)
        unseen_mask = np.ones(len(params), dtype=bool)
        for index, parameter in enumerate(params):
            unseen_mask[index] = not np.any(
                np.all(
                    np.isclose(
                        trained,
                        parameter[None, :],
                        rtol=1e-5,
                        atol=1e-5,
                    ),
                    axis=1,
                )
            )
        params = params[unseen_mask]
    return [[float(value) for value in row] for row in params]


def validate_explicit_targets(raw: str, parameter_dim: int) -> list[list[float]]:
    targets = json.loads(raw)
    if (
        not isinstance(targets, list)
        or not targets
        or any(
            not isinstance(values, list) or len(values) != parameter_dim
            for values in targets
        )
    ):
        raise ValueError(
            "--targets-json must be a non-empty list of parameter vectors "
            f"with dimension {parameter_dim}"
        )
    return [[float(value) for value in values] for values in targets]


def read_completed_indices(path: Path, required_steps: set[int]) -> set[int]:
    if not path.exists():
        return set()
    observed: dict[int, set[int]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            target_index = int(row["target_index"])
            observed.setdefault(target_index, set()).add(int(row["step"]))
    return {
        target_index
        for target_index, steps in observed.items()
        if required_steps.issubset(steps)
    }


def append_rows(path: Path, rows: list[dict[str, object]]) -> None:
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def append_jsonl(path: Path, payload: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    if sorted(set(args.steps)) != args.steps or args.steps[0] <= 0:
        raise ValueError("--steps must be unique, positive and increasing")
    if args.head_width is not None and args.head_width <= 0:
        raise ValueError("--head-width must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.stop_index is not None and args.stop_index <= args.start_index:
        raise ValueError("--stop-index must be greater than --start-index")

    spec = CASES[args.case]
    source_run = (
        Path(args.source_run).resolve()
        if args.source_run
        else PROJECT_ROOT / str(spec["run_dir"])
    )
    source_checkpoint = checkpoint(source_run)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    parameter_dim = int(spec["parameter_dim"])
    if args.targets_json:
        targets = validate_explicit_targets(args.targets_json, parameter_dim)
        selection = "explicit"
    else:
        targets = all_grid_targets(
            source_run,
            parameter_dim,
            include_trained=args.include_trained,
        )
        selection = "full_test_grid" if args.include_trained else "all_unseen_test_grid"
    if args.start_index or args.stop_index is not None:
        full_count = len(targets)
        stop_index = args.stop_index if args.stop_index is not None else full_count
        if args.start_index >= full_count or stop_index > full_count:
            raise ValueError(
                f"target slice [{args.start_index}:{stop_index}] exceeds "
                f"the selected target count {full_count}"
            )
        targets = targets[args.start_index:stop_index]
        selection = (
            f"{selection}_slice_{args.start_index}_{stop_index}_of_{full_count}"
        )
    if args.limit is not None:
        targets = targets[: args.limit]
        selection = f"{selection}_prefix_gate"
    if not targets:
        raise RuntimeError("no target parameters selected")

    head_width = (
        int(args.head_width)
        if args.head_width is not None
        else max(12, int(spec["hidden_dim"]) // 2)
    )
    config = json.loads((source_run / "config.json").read_text(encoding="utf-8"))
    manifest = {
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
        "target_selection": selection,
        "target_count": len(targets),
        "targets": targets,
        "adaptation": {
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "checkpoints": args.steps,
            "base_network_frozen": True,
            "residual_head_hidden_layers": 1,
            "residual_head_hidden_width": head_width,
            "residual_head_zero_output_initialization": True,
            "adaptation_clock": (
                "optimizer iterations only, CUDA-synchronized; excludes model "
                "restore and metric evaluation"
            ),
        },
        "save_models": args.save_models,
        "save_plots": args.save_plots,
    }
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        comparable_keys = [
            "method",
            "case",
            "seed",
            "source_run",
            "source_checkpoint",
            "target_selection",
            "target_count",
            "targets",
            "adaptation",
            "save_models",
            "save_plots",
        ]
        if any(previous.get(key) != manifest.get(key) for key in comparable_keys):
            raise SystemExit(
                f"refusing to resume with a changed protocol: {manifest_path}"
            )
        started_at = previous.get("started_at", utc_now())
    else:
        started_at = utc_now()
    manifest["started_at"] = started_at
    manifest["last_updated_at"] = utc_now()
    manifest["status"] = "running"
    write_json(manifest_path, manifest)

    curves_path = output / "curves.csv"
    resources_path = output / "resources.jsonl"
    required_steps = {0, *args.steps}
    completed = read_completed_indices(curves_path, required_steps)

    for target_index, target_values in enumerate(targets):
        if target_index in completed:
            continue
        target_pipeline_started = time.perf_counter()
        reset_global_config()
        cfg.random_seed = args.seed
        cfg.set_random_seed(args.seed)
        parameter = np.asarray(target_values, dtype=np.float32)
        module = importlib.import_module(str(spec["module"]))
        base_model = module.get_model(
            config,
            x_params_fixed=None,
            param_selected_strategy="uniform",
            max_replay_num_params=None,
        )
        base_model.restore(str(source_checkpoint))
        zero_shot = metric_row(module, base_model, parameter, spec)
        target_rows: list[dict[str, object]] = [
            {
                "case": args.case,
                "seed": args.seed,
                "target_index": target_index,
                "parameter": json.dumps(target_values),
                "step": 0,
                "cumulative_adapt_seconds": 0.0,
                **zero_shot,
            }
        ]

        finetune = FinetuneModel(
            base_model,
            [
                int(spec["hidden_dim"]),
                head_width,
                int(spec["output_dim"]),
            ],
        )
        with torch.no_grad():
            finetune.net.linears[-1].weight.zero_()
            finetune.net.linears[-1].bias.zero_()
        trainable_parameters = sum(
            value.numel() for value in finetune.net.get_trainable_parameters()
        )
        frozen_parameters = sum(value.numel() for value in base_model.net.parameters())
        finetune.compile(
            "adam",
            lr=args.learning_rate,
            finetune_param=parameter[None, :],
        )
        cumulative_seconds = 0.0
        previous_step = 0
        for target_step in args.steps:
            synchronize_cuda()
            started = time.perf_counter()
            finetune.train(iterations=target_step - previous_step)
            synchronize_cuda()
            cumulative_seconds += time.perf_counter() - started
            metrics = metric_row(module, finetune, parameter, spec)
            target_rows.append(
                {
                    "case": args.case,
                    "seed": args.seed,
                    "target_index": target_index,
                    "parameter": json.dumps(target_values),
                    "step": target_step,
                    "cumulative_adapt_seconds": cumulative_seconds,
                    **metrics,
                }
            )
            previous_step = target_step

        if args.save_models or args.save_plots:
            target_dir = output / f"target_{target_index}"
            target_dir.mkdir(parents=True, exist_ok=True)
        if args.save_models:
            finetune.save(str(target_dir / "model"))
        if args.save_plots:
            metric_list = ["mse", "l2 relative error", "max absolute error"]
            zero_fields = module.evaluate_param(base_model, parameter, metric_list)
            final_fields = module.evaluate_param(finetune, parameter, metric_list)
            module.plot_param(
                *zero_fields[1:],
                str(target_dir) + "/",
                parameter,
                pic_tile="zero_shot_",
            )
            module.plot_param(
                *final_fields[1:],
                str(target_dir) + "/",
                parameter,
                pic_tile=f"finetuned_{args.steps[-1]}step_",
            )
        append_rows(curves_path, target_rows)
        append_jsonl(
            resources_path,
            {
                "target_index": target_index,
                "parameter": target_values,
                "trainable_finetune_parameters": trainable_parameters,
                "frozen_base_parameters": frozen_parameters,
                "total_adapt_seconds": cumulative_seconds,
                "target_pipeline_seconds": time.perf_counter()
                - target_pipeline_started,
                "completed_at": utc_now(),
            },
        )
        completed.add(target_index)
        manifest["completed_targets"] = len(completed)
        manifest["last_updated_at"] = utc_now()
        write_json(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "case": args.case,
                    "target_index": target_index,
                    "target_count": len(targets),
                    "parameter": target_values,
                    "adapt_seconds": cumulative_seconds,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    manifest["completed_targets"] = len(completed)
    manifest["last_updated_at"] = utc_now()
    manifest["completed_at"] = utc_now()
    manifest["status"] = "completed"
    write_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
