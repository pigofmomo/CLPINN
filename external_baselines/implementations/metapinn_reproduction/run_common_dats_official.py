from __future__ import annotations

"""Run the official DATS Burgers HyperPINN architecture on the common protocol."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from metapinn.dats_hyperpinn import DATSOfficialHyperPINN
from metapinn.train import seed_everything
from run_common_burgers_param import COMMON_TRUTH_DIR, common_grid_relative_l2, train


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--task-batch-size", type=int, default=4)
    parser.add_argument("--n-interior", type=int, default=512)
    parser.add_argument("--n-boundary", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--initial-weight", type=float, default=1.0)
    parser.add_argument("--boundary-weight", type=float, default=1.0)
    parser.add_argument("--parameter-weight-exponent", type=float, default=0.0)
    parser.add_argument("--p-min", type=float, default=0.01)
    parser.add_argument("--p-max", type=float, default=1.0)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument(
        "--reference-dir",
        default=str(COMMON_TRUTH_DIR),
    )
    return parser.parse_args()


def main() -> int:
    args = arguments()
    if args.steps <= 0 or args.task_batch_size <= 0 or args.test_count <= 0:
        raise SystemExit("steps, task-batch-size and test-count must be positive")
    if not 0 < args.p_min < args.p_max:
        raise SystemExit("expected 0 < p-min < p-max")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    reference_dir = Path(args.reference_dir).resolve()
    test_parameters = np.linspace(args.p_min, args.p_max, args.test_count)
    seed_everything(args.seed)
    model = DATSOfficialHyperPINN(args.p_min, args.p_max).to(device)
    history, elapsed, peak = train(model, args, device)
    torch.save(model.state_dict(), output / "dats_official_hyperpinn.pt")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    rows = []
    for parameter in test_parameters:
        rows.append(
            {
                "method": "dats_official_hyperpinn",
                "seed": args.seed,
                "p": float(parameter),
                "physical_nu": float(parameter / math.pi),
                "relative_l2": common_grid_relative_l2(
                    model,
                    float(parameter),
                    args.p_min,
                    args.p_max,
                    device,
                    reference_dir,
                ),
                "train_seconds": elapsed,
                "peak_cuda_memory_bytes": peak if peak is not None else "",
                "parameters": parameter_count,
                "optimizer_steps": args.steps,
                "sampled_interior_evaluations": (
                    args.steps * args.task_batch_size * args.n_interior
                ),
            }
        )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    values = np.asarray([float(row["relative_l2"]) for row in rows])
    aggregate = {
        "mean_relative_l2": float(values.mean()),
        "median_relative_l2": float(np.median(values)),
        "max_relative_l2": float(values.max()),
    }
    run_summary = {
        "protocol": "PINN_cl Burgers: p in [0.01, 1], physical nu=p/pi",
        "method": "dats_official_hyperpinn",
        "config": vars(args),
        "aggregates": {"dats_official_hyperpinn": aggregate},
        "histories": {"dats_official_hyperpinn": history},
    }
    (output / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "aggregates": run_summary["aggregates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
