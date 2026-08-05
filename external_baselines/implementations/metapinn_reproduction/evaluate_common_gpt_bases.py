from __future__ import annotations

"""Evaluate saved common-protocol GPT bases without retraining them."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from metapinn.burgers import BurgersProblem
from metapinn.gpt_pinn_cached import (
    FrozenBasisCombination,
    coefficient_loss,
    fit_cached_coefficients_backtracking,
    interpolation_coefficients,
    precompute_basis_cache,
)
from metapinn.model import MLP
from run_common_burgers_param import COMMON_TRUTH_DIR, common_grid_relative_l2


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--initial-learning-rate", type=float, default=2e-2)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--reference-dir", type=Path, default=COMMON_TRUTH_DIR)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    basis_dir = Path(args.basis_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((basis_dir / "run_summary.json").read_text(encoding="utf-8"))
    config = source["config"]
    basis_parameters = [float(value) for value in source["chosen_basis_p"]]
    device = torch.device(args.device)
    bases = []
    for index, parameter in enumerate(basis_parameters):
        model = MLP(hidden_layers=4, width=20).to(device)
        checkpoint = basis_dir / f"basis_{index}_p_{parameter:.8f}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        bases.append(model)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(config["seed"]) + 900000)
    batch = BurgersProblem(1.0, device).sample(
        int(config["n_interior"]), int(config["n_boundary"]), generator
    )
    cache = precompute_basis_cache(bases, batch)
    reference_dir = args.reference_dir.resolve()
    rows: list[dict[str, int | float | str | bool]] = []
    for parameter in np.linspace(float(config["p_min"]), float(config["p_max"]), args.test_count):
        parameter = float(parameter)
        initial = interpolation_coefficients(basis_parameters, parameter, device)
        initial_loss = float(coefficient_loss(cache, initial, parameter / math.pi).detach().cpu())
        for method, coefficients, physics_loss, seconds, diagnostics in (
            (
                "nearest_two_interpolation_no_update",
                initial,
                initial_loss,
                0.0,
                {
                    "requested_steps": 0,
                    "accepted_steps": 0,
                    "total_backtracks": 0,
                    "smallest_accepted_learning_rate": 0.0,
                    "stopped_nonfinite": False,
                },
            ),
            _fit_stable(
                cache,
                basis_parameters,
                parameter,
                args.steps,
                args.initial_learning_rate,
            ),
        ):
            model = FrozenBasisCombination(bases, coefficients).to(device)
            rows.append(
                {
                    "method": method,
                    "p": parameter,
                    "physical_nu": parameter / math.pi,
                    "relative_l2": common_grid_relative_l2(
                        model,
                        parameter,
                        float(config["p_min"]),
                        float(config["p_max"]),
                        device,
                        reference_dir,
                    ),
                    "final_physics_loss": physics_loss,
                    "online_coefficient_seconds": seconds,
                    "coefficient_abs_max": float(coefficients.abs().max().cpu()),
                    **diagnostics,
                }
            )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregates = {}
    for method in sorted({str(row["method"]) for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        values = np.asarray([float(row["relative_l2"]) for row in selected])
        aggregates[method] = {
            "mean_relative_l2": float(values.mean()),
            "median_relative_l2": float(np.median(values)),
            "max_relative_l2": float(values.max()),
            "mean_physics_loss": float(np.mean([float(row["final_physics_loss"]) for row in selected])),
            "online_total_seconds": float(sum(float(row["online_coefficient_seconds"]) for row in selected)),
            "mean_accepted_steps": float(np.mean([int(row["accepted_steps"]) for row in selected])),
            "mean_total_backtracks": float(np.mean([int(row["total_backtracks"]) for row in selected])),
        }
    result = {
        "source_basis_dir": str(basis_dir),
        "source_fixed_step_result": "invalid: non-finite from p=0.24 onward",
        "evaluation_config": vars(args),
        "aggregates": aggregates,
        "label_boundary": (
            "interpolation and Armijo-stabilized diagnostics of a reduced-budget GPT-PINN "
            "adaptation; neither is the official fixed-step budget"
        ),
    }
    (output / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "aggregates": aggregates}, indent=2))
    return 0


def _fit_stable(
    cache,
    basis_parameters: list[float],
    parameter: float,
    steps: int,
    initial_learning_rate: float,
):
    started = time.perf_counter()
    coefficients, loss, diagnostics = fit_cached_coefficients_backtracking(
        cache,
        basis_parameters,
        parameter,
        parameter / math.pi,
        steps,
        initial_learning_rate,
    )
    seconds = time.perf_counter() - started
    return "armijo_stabilized_coefficients", coefficients, loss, seconds, diagnostics


if __name__ == "__main__":
    raise SystemExit(main())
