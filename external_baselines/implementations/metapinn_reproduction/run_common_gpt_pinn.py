from __future__ import annotations

"""Run a pre-registered GPT-PINN mechanism adaptation on PINN_cl Burgers."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from metapinn.burgers import BurgersProblem
from metapinn.gpt_pinn import train_full_basis
from metapinn.gpt_pinn_cached import (
    FrozenBasisCombination,
    fit_cached_coefficients,
    precompute_basis_cache,
)
from metapinn.model import MLP
from metapinn.train import TrainSettings, seed_everything
from run_common_burgers_param import COMMON_TRUTH_DIR, common_grid_relative_l2


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--p-min", type=float, default=0.01)
    parser.add_argument("--p-max", type=float, default=1.0)
    parser.add_argument("--candidate-count", type=int, default=33)
    parser.add_argument("--basis-count", type=int, default=9)
    parser.add_argument("--basis-adam-steps", type=int, default=2000)
    parser.add_argument("--basis-learning-rate", type=float, default=5e-3)
    parser.add_argument("--coefficient-selection-steps", type=int, default=500)
    parser.add_argument("--coefficient-test-steps", type=int, default=1000)
    parser.add_argument("--coefficient-learning-rate", type=float, default=2e-2)
    parser.add_argument("--n-interior", type=int, default=512)
    parser.add_argument("--n-boundary", type=int, default=64)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument(
        "--reference-dir",
        default=str(COMMON_TRUTH_DIR),
    )
    return parser.parse_args()


def main() -> int:
    args = arguments()
    if not 0 < args.p_min < args.p_max:
        raise SystemExit("expected 0 < p-min < p-max")
    if not 0 < args.basis_count <= args.candidate_count:
        raise SystemExit("basis-count must be in [1, candidate-count]")
    if min(
        args.basis_adam_steps,
        args.coefficient_selection_steps,
        args.coefficient_test_steps,
        args.n_interior,
        args.n_boundary,
        args.test_count,
    ) <= 0:
        raise SystemExit("all step, point and test counts must be positive")

    seed_everything(args.seed)
    device = torch.device(args.device)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference_dir = Path(args.reference_dir).resolve()
    (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    def make_model() -> MLP:
        return MLP(hidden_layers=4, width=20).to(device)

    basis_settings = TrainSettings(
        adam_steps=args.basis_adam_steps,
        adam_lr=args.basis_learning_rate,
        lbfgs_steps=0,
        n_interior=args.n_interior,
        n_boundary=args.n_boundary,
        eval_every=max(1, args.basis_adam_steps // 10),
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + 900000)
    cache_batch = BurgersProblem(1.0, device).sample(
        args.n_interior, args.n_boundary, generator
    )
    candidates = [float(value) for value in np.linspace(args.p_min, args.p_max, args.candidate_count)]
    chosen = [candidates[len(candidates) // 2]]
    bases: list[MLP] = []
    greedy_history: list[dict[str, float | int]] = []
    basis_training_seconds = 0.0
    selection_seconds = 0.0
    selection_updates = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    offline_started = time.perf_counter()

    for basis_index in range(args.basis_count):
        parameter = chosen[basis_index]
        started = time.perf_counter()
        basis = train_full_basis(
            parameter / math.pi,
            device,
            make_model,
            basis_settings,
            args.seed + 1000 * basis_index,
        )
        basis_training_seconds += time.perf_counter() - started
        bases.append(basis)
        torch.save(basis.state_dict(), output / f"basis_{basis_index}_p_{parameter:.8f}.pt")
        cache = precompute_basis_cache(bases, cache_batch)
        remaining = [candidate for candidate in candidates if candidate not in chosen]
        if basis_index + 1 == args.basis_count or not remaining:
            break
        started = time.perf_counter()
        candidate_losses = []
        for candidate in remaining:
            _, loss = fit_cached_coefficients(
                cache,
                chosen,
                candidate,
                candidate / math.pi,
                args.coefficient_selection_steps,
                args.coefficient_learning_rate,
            )
            candidate_losses.append((loss, candidate))
            selection_updates += args.coefficient_selection_steps
        selection_seconds += time.perf_counter() - started
        largest_loss, next_parameter = max(candidate_losses)
        chosen.append(next_parameter)
        greedy_history.append(
            {
                "basis_count": len(bases),
                "largest_candidate_loss": float(largest_loss),
                "next_p": float(next_parameter),
                "candidate_count_evaluated": len(remaining),
            }
        )

    offline_seconds = time.perf_counter() - offline_started
    cache = precompute_basis_cache(bases, cache_batch)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    rows: list[dict[str, float | int | str]] = []
    online_total_seconds = 0.0
    for parameter in np.linspace(args.p_min, args.p_max, args.test_count):
        started = time.perf_counter()
        coefficients, physics_loss = fit_cached_coefficients(
            cache,
            chosen,
            float(parameter),
            float(parameter) / math.pi,
            args.coefficient_test_steps,
            args.coefficient_learning_rate,
        )
        online_seconds = time.perf_counter() - started
        online_total_seconds += online_seconds
        combination = FrozenBasisCombination(bases, coefficients).to(device)
        rows.append(
            {
                "method": "gpt_pinn_common_budget_adaptation",
                "seed": args.seed,
                "p": float(parameter),
                "physical_nu": float(parameter) / math.pi,
                "relative_l2": common_grid_relative_l2(
                    combination,
                    float(parameter),
                    args.p_min,
                    args.p_max,
                    device,
                    reference_dir,
                ),
                "final_physics_loss": physics_loss,
                "online_coefficient_seconds": online_seconds,
                "online_trainable_parameters": len(bases),
            }
        )

    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    values = np.asarray([float(row["relative_l2"]) for row in rows])
    basis_parameters = sum(parameter.numel() for basis in bases for parameter in basis.parameters())
    summary = {
        "method": "GPT-PINN mechanism, common-protocol budget adaptation (not official budget)",
        "config": vars(args),
        "chosen_basis_p": chosen,
        "greedy_history": greedy_history,
        "aggregates": {
            "mean_relative_l2": float(values.mean()),
            "median_relative_l2": float(np.median(values)),
            "max_relative_l2": float(values.max()),
        },
        "cost": {
            "offline_seconds": offline_seconds,
            "basis_training_seconds": basis_training_seconds,
            "candidate_selection_seconds": selection_seconds,
            "online_total_seconds_for_all_test_parameters": online_total_seconds,
            "online_mean_seconds_per_parameter": online_total_seconds / args.test_count,
            "basis_training_interior_evaluations": (
                args.basis_count * args.basis_adam_steps * args.n_interior
            ),
            "candidate_coefficient_updates": selection_updates,
            "test_coefficient_updates": args.test_count * args.coefficient_test_steps,
            "stored_basis_parameters": basis_parameters,
            "online_trainable_parameters": len(bases),
            "peak_cuda_memory_bytes": peak,
        },
        "protocol": "PINN_cl Burgers p in [0.01,1], physical nu=p/pi; fixed coefficient cache",
    }
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), **summary["aggregates"], "cost": summary["cost"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
