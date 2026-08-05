from __future__ import annotations

"""Re-evaluate saved Meta-PINN checkpoints on the paper's 256x100 grid."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch


EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
META_IMPLEMENTATION = EXTERNAL_ROOT / "implementations" / "metapinn_reproduction"
DEFAULT_REFERENCE = (
    EXTERNAL_ROOT / "data" / "paper_fidelity" / "metapinn_burgers_256x100"
)
sys.path.insert(0, str(META_IMPLEMENTATION))

from metapinn.model import MLP  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--reference-dir", default=str(DEFAULT_REFERENCE))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    args = arguments()
    run_dir = Path(args.run_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    device = torch.device(args.device)
    source_rows = read_rows(run_dir / "summary.csv")
    curve_rows = read_rows(run_dir / "curves.csv")
    output_rows: list[dict[str, object]] = []

    for source in source_rows:
        method = source["method"]
        nu = float(source["nu"])
        checkpoint = run_dir / f"adapted_{method}_nu_{nu:.6f}.pt"
        model = MLP(
            hidden_layers=int(config["hidden_layers"]),
            width=int(config["width"]),
        ).to(device)
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True),
            strict=True,
        )
        with np.load(reference_dir / f"burgers_nu_{nu:.6f}.npz") as data:
            x = np.asarray(data["x"], dtype=np.float64)
            t = np.asarray(data["t"], dtype=np.float64)
            reference = np.asarray(data["solution"], dtype=np.float64).reshape(-1)
        if x.size != 256 or t.size != 100:
            raise ValueError("paper-grid Meta-PINN evaluation requires 256x100 truth")
        xx, tt = np.meshgrid(x, t, indexing="xy")
        points = np.column_stack((xx.reshape(-1), tt.reshape(-1)))
        with torch.no_grad():
            prediction = (
                model(
                    torch.as_tensor(
                        points, dtype=torch.float32, device=device
                    )
                )
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
            )
        final_error = float(
            np.linalg.norm(prediction - reference) / np.linalg.norm(reference)
        )
        selected_curves = [
            row
            for row in curve_rows
            if row["method"] == method and np.isclose(float(row["nu"]), nu)
        ]
        adam_rows = [
            row for row in selected_curves if row["optimizer"] == "adam"
        ]
        lbfgs_rows = [
            row for row in selected_curves if row["optimizer"] == "lbfgs"
        ]
        adam_seconds = (
            float(adam_rows[-1]["elapsed_seconds"]) if adam_rows else float("nan")
        )
        total_seconds = float(source["adapt_seconds"])
        output_rows.append(
            {
                "nu": nu,
                "method": method,
                "paper_grid_final_relative_l2": final_error,
                "runner_grid_final_relative_l2": float(
                    source["final_relative_l2"]
                ),
                "adam_seconds": adam_seconds,
                "lbfgs_seconds": (
                    float(lbfgs_rows[-1]["elapsed_seconds"]) - adam_seconds
                    if lbfgs_rows
                    else 0.0
                ),
                "total_adapt_seconds": total_seconds,
            }
        )

    output_csv = run_dir / "paper_grid_metrics.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    paper_table_1 = {
        "random": {
            "mean_final_relative_l2": 5.1e-3,
            "mean_lbfgs_seconds": 146.0,
        },
        "center": {
            "mean_final_relative_l2": 6.4e-3,
            "mean_lbfgs_seconds": 63.0,
        },
        "spline": {
            "mean_final_relative_l2": 5.9e-3,
            "mean_lbfgs_seconds": 40.0,
        },
    }
    aggregates: dict[str, dict[str, float]] = {}
    for method in ("random", "center", "spline"):
        selected = [row for row in output_rows if row["method"] == method]
        errors = np.asarray(
            [float(row["paper_grid_final_relative_l2"]) for row in selected]
        )
        lbfgs_seconds = np.asarray(
            [float(row["lbfgs_seconds"]) for row in selected]
        )
        aggregates[method] = {
            "mean_final_relative_l2": float(errors.mean()),
            "std_final_relative_l2": float(errors.std()),
            "mean_lbfgs_seconds": float(lbfgs_seconds.mean()),
        }
    summary = {
        "status": "paper-grid re-evaluation of saved independent reproduction",
        "run_dir": str(run_dir),
        "reference_dir": str(reference_dir),
        "grid": {"nx": 256, "nt": 100},
        "aggregates": aggregates,
        "paper_table_1_reference": paper_table_1,
        "notes": [
            "Absolute CPU/GPU wall time is hardware-dependent; compare method ordering.",
            "The paper does not publish all offline optimizer budgets used for support PINNs.",
        ],
    }
    (run_dir / "paper_grid_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
