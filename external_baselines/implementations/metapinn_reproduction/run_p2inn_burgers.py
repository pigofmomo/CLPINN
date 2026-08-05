from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from metapinn.p2inn import (
    ConcatenatedPINN,
    FixedParameterModel,
    P2INN,
    ParametricTrainSettings,
    train_parametric_model,
)
from metapinn.train import relative_l2, seed_everything

EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = EXTERNAL_ROOT / "results" / "new_runs"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P2INN Burgers reproduction")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT / "p2inn_pilot"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--nu-min", type=float, default=0.005)
    parser.add_argument("--nu-max", type=float, default=0.05)
    parser.add_argument("--test-nus", type=float, nargs="*", default=[0.011, 0.023, 0.041])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--task-batch-size", type=int, default=4)
    parser.add_argument("--n-interior", type=int, default=512)
    parser.add_argument("--n-boundary", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=50)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    if args.smoke:
        args.output_dir = str(DEFAULT_OUTPUT_ROOT / "p2inn_smoke")
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
        args.test_nus = [0.023]
        args.steps = 3
        args.task_batch_size = 2
        args.n_interior = 32
        args.n_boundary = 16
        args.width = 12
    seed_everything(args.seed)
    device = torch.device(args.device)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    settings = ParametricTrainSettings(
        steps=args.steps,
        task_batch_size=args.task_batch_size,
        n_interior=args.n_interior,
        n_boundary=args.n_boundary,
        learning_rate=args.learning_rate,
    )

    rows = []
    histories = {}
    for method in ("concat", "p2inn"):
        seed_everything(args.seed)
        model = (
            ConcatenatedPINN(width=args.width, hidden_layers=6)
            if method == "concat"
            else P2INN(width=args.width, encoder_width=2 * args.width)
        ).to(device)
        start = time.perf_counter()
        model, history = train_parametric_model(
            model, args.nu_min, args.nu_max, device, settings, args.seed
        )
        train_seconds = time.perf_counter() - start
        histories[method] = history
        torch.save(model.state_dict(), output / f"{method}.pt")
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        for nu in args.test_nus:
            fixed = FixedParameterModel(model, nu, args.nu_min, args.nu_max)
            rows.append(
                {
                    "nu": nu,
                    "method": method,
                    "zero_shot_relative_l2": relative_l2(fixed, nu, device),
                    "train_seconds": train_seconds,
                    "parameters": parameter_count,
                }
            )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "method": "P2INN phase-1 Burgers adaptation",
        "mean_zero_shot_relative_l2": {
            method: float(np.mean([row["zero_shot_relative_l2"] for row in rows if row["method"] == method]))
            for method in ("concat", "p2inn")
        },
        "histories": histories,
    }
    (output / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
