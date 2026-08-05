#!/usr/bin/env python3
"""Fine-tune a trained capacity-matched P2INN on the same targets as CL-PINN."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path
import time

import numpy as np

import cl_pinn as dde
import cl_pinn.config as cfg
from cl_pinn.data.samplers import FixedSampler
from cl_pinn.experiment_config import (
    configure_model_from_global_config,
    reset_global_config,
)

from run_p2inn_four_pde import CASES, GeneralP2INN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--target-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, nargs="+", default=[25, 50, 100, 250, 500])
    parser.add_argument("--learning-rate", type=float, default=0.001)
    return parser.parse_args()


def checkpoint(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("run_0_seed_*/model-*.pt"))
    if not candidates:
        raise FileNotFoundError(f"missing P2INN checkpoint under {run_dir}")
    return candidates[-1]


def metric_row(module, model, parameter: np.ndarray, spec: dict) -> dict[str, float]:
    evaluated = module.evaluate_param(
        model,
        parameter,
        ["mse", "l2 relative error", "max absolute error"],
    )[0]
    parameter_dim = len(spec["parameter_columns"])
    return {
        name: float(value)
        for name, value in zip(
            spec["metric_columns"], evaluated[parameter_dim:]
        )
    }


def main() -> int:
    args = parse_args()
    if sorted(set(args.steps)) != args.steps or args.steps[0] <= 0:
        raise ValueError("--steps must be unique, positive and increasing")
    source = Path(args.source_dir).resolve()
    target_summary_path = Path(args.target_summary).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    source_summary = json.loads(
        (source / "run_summary.json").read_text(encoding="utf-8")
    )
    target_summary = json.loads(
        target_summary_path.read_text(encoding="utf-8")
    )
    if source_summary["case"] != args.case or target_summary["case"] != args.case:
        raise ValueError("case mismatch between arguments and summaries")
    targets = target_summary["target_selection"]["targets"]
    spec = CASES[args.case]
    module = importlib.import_module(str(spec["module"]))
    source_checkpoint = checkpoint(source)
    capacity = source_summary["capacity_match"]
    config = dict(source_summary["config"])
    curve_rows: list[dict[str, object]] = []
    resources: list[dict[str, object]] = []

    for target_index, target_values in enumerate(targets):
        reset_global_config()
        cfg.random_seed = args.seed
        cfg.set_random_seed(args.seed)
        parameter = np.asarray(target_values, dtype=np.float32)
        base = module.get_model(
            config,
            x_params_fixed=None,
            param_selected_strategy="uniform",
            max_replay_num_params=None,
        )
        net = GeneralP2INN(
            int(spec["coord_dim"]),
            int(spec["param_dim"]),
            int(spec["output_dim"]),
            int(capacity["latent_width"]),
            int(capacity["encoder_width"]),
        )
        net._input_transform = base.net._input_transform
        net._output_transform = base.net._output_transform
        model = dde.ParamModel(base.data, net)
        configure_model_from_global_config(model)
        model.restore(str(source_checkpoint))
        zero_shot = metric_row(module, model, parameter, spec)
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

        model.data.param_select_strategy = "fixed"
        model.data.parameter_sampler = FixedSampler()
        model.data.x_params_fixed = parameter[None, :]
        model.data.resample_train_points()
        model.compile("adam", lr=args.learning_rate)
        cumulative_seconds = 0.0
        previous_step = 0
        for target_step in args.steps:
            started = time.perf_counter()
            model.train(iterations=target_step - previous_step)
            cumulative_seconds += time.perf_counter() - started
            metrics = metric_row(module, model, parameter, spec)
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
        model.save(str(target_dir / "model"))
        resources.append(
            {
                "target_index": target_index,
                "parameter": target_values,
                "trainable_parameters": sum(
                    value.numel() for value in model.net.parameters()
                ),
                "total_adapt_seconds": cumulative_seconds,
            }
        )

    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)
    summary = {
        "method": "capacity-matched P2INN full-network test-time adaptation",
        "official_p2inn_adaptation_protocol": False,
        "case": args.case,
        "seed": args.seed,
        "source_dir": str(source),
        "source_checkpoint": str(source_checkpoint),
        "target_summary": str(target_summary_path),
        "targets": targets,
        "adaptation": {
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "checkpoints": args.steps,
            "full_network_trainable": True,
        },
        "resources": resources,
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
