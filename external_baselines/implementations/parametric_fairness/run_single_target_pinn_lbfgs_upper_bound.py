#!/usr/bin/env python3
"""Continue one predeclared standard-PINN target with native L-BFGS."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from run_p2inn_four_pde import CASES
from run_single_target_pinn_common_protocol import (
    TARGETS,
    build_coordinate_only_model,
    metrics,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--target-index", type=int, default=0)
    parser.add_argument("--adam-run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--physical-gpu", type=int)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)
    spec = dict(CASES[args.case])
    spec["mse_columns"] = (
        ["mse_u", "mse_v", "mse_p"] if args.case == "kovasznay" else ["mse"]
    )
    spec["l2_columns"] = (
        ["relative_l2_u", "relative_l2_v", "relative_l2_p"]
        if args.case == "kovasznay"
        else ["relative_l2"]
    )
    module = __import__(str(spec["module"]), fromlist=["dummy"])
    config = dict(spec["config"])
    config.update(
        {
            "num_params": 1,
            "regularize": False,
            "reference_eval_enabled": False,
            "replay_sample_mode": "legacy_sparse",
        }
    )
    target_values = TARGETS[args.case][args.target_index]
    target = np.asarray(target_values, dtype=np.float32)
    model = build_coordinate_only_model(module, spec, config, target, args.seed, device)
    checkpoint = Path(args.adam_run_dir).resolve() / f"target_{args.target_index}" / "final_model.pt"
    model.net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    loss_weights = [1, 1, 5] if args.case == "burgers" else None
    # DeepXDE installs its prediction callable during compile.  Compile without
    # taking an Adam step so the restored Adam-5000 metrics can be verified.
    model.compile("adam", lr=1e-3, loss_weights=loss_weights)
    before = metrics(module, spec, model, target)
    model.compile("L-BFGS-B", loss_weights=loss_weights)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started_step = int(getattr(model.train_state, "step", 0))
    started = time.perf_counter()
    model.train(iterations=int(config["lbfgs_iterations"]), display_every=1000)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
    actual_step_delta = int(getattr(model.train_state, "step", 0)) - started_step
    after = metrics(module, spec, model, target)
    torch.save(model.net.state_dict(), output / "final_model_after_lbfgs.pt")
    row = {
        "case": args.case,
        "seed": args.seed,
        "target_index": args.target_index,
        "parameter": json.dumps(target_values),
        "adam_steps_before_lbfgs": 5000,
        "lbfgs_requested_iterations": int(config["lbfgs_iterations"]),
        "reported_model_step_delta": actual_step_delta,
        "cuda_synchronized_lbfgs_seconds": elapsed,
        "peak_training_memory_bytes": peak,
        "before_macro_mse": before["target_macro_mse"],
        "after_macro_mse": after["target_macro_mse"],
        "before_macro_relative_l2": before["target_macro_relative_l2"],
        "after_macro_relative_l2": after["target_macro_relative_l2"],
        "finite_after": after["finite"],
    }
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    provenance = {
        "purpose": "optional attainable-accuracy upper bound; not part of equal-Adam-step main comparison",
        "target_selection": "target index 0 fixed before any L-BFGS result was observed",
        "physical_gpu": args.physical_gpu,
        "source_adam_checkpoint": str(checkpoint),
        "config": config,
        "result": row,
        "component_metrics_before": before,
        "component_metrics_after": after,
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
