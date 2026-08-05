"""Evaluate adapted Burgers PINNs against PINN_cl's numerical truth files.

This leaves the reproduction training code unchanged and only standardizes the
post-training grid and reference solution for a controlled comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from metapinn.model import MLP


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--truth-dir", type=Path, required=True)
    parser.add_argument("--p-values", type=float, nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["random", "center", "spline"])
    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    device = torch.device(args.device)
    run_dir = args.run_dir.resolve()
    truth_dir = args.truth_dir.resolve()

    x = np.linspace(-1.0, 1.0, 200)
    t = np.linspace(0.0, 1.0, 100)
    xx, tt = np.meshgrid(x, t)
    points = torch.as_tensor(
        np.column_stack((xx.ravel(), tt.ravel())), dtype=torch.float32, device=device
    )

    rows: list[dict[str, float | str]] = []
    for method in args.methods:
        for p in args.p_values:
            nu = float(p / np.pi)
            checkpoint = run_dir / f"adapted_{method}_nu_{nu:.6f}.pt"
            model = MLP(hidden_layers=args.hidden_layers, width=args.width).to(device)
            model.load_state_dict(
                torch.load(checkpoint, map_location=device, weights_only=True)
            )
            model.eval()
            with torch.no_grad():
                prediction = model(points).cpu().numpy().reshape(100, 200)
            truth = np.load(truth_dir / f"Burgers_nu_{p:.2e}.npy")
            difference = prediction - truth
            rows.append(
                {
                    "method": method,
                    "p": p,
                    "nu": nu,
                    "relative_l2": float(np.linalg.norm(difference) / np.linalg.norm(truth)),
                    "mse": float(np.mean(difference**2)),
                    "max_absolute_error": float(np.max(np.abs(difference))),
                }
            )

    csv_path = run_dir / "common_numeric_truth_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {
        "comparison_grid": {"nx": 200, "nt": 100, "x": [-1.0, 1.0], "t": [0.0, 1.0]},
        "truth_dir": str(truth_dir),
        "p_values": args.p_values,
        "methods": {},
    }
    for method in args.methods:
        selected = [row for row in rows if row["method"] == method]
        summary["methods"][method] = {
            "mean_relative_l2": float(np.mean([row["relative_l2"] for row in selected])),
            "mean_mse": float(np.mean([row["mse"] for row in selected])),
            "worst_max_absolute_error": float(
                np.max([row["max_absolute_error"] for row in selected])
            ),
        }
    json_path = run_dir / "common_numeric_truth_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
