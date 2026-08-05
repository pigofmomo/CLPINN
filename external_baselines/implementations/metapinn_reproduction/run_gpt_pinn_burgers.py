from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from metapinn.burgers import BurgersProblem
from metapinn.gpt_pinn import (
    CoefficientSettings,
    fit_coefficients,
    greedy_generate_bases,
)
from metapinn.model import MLP
from metapinn.train import TrainSettings, relative_l2, seed_everything, train_model

EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = EXTERNAL_ROOT / "results" / "new_runs"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPT-PINN Burgers reproduction")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT / "gpt_pinn_pilot"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--nu-min", type=float, default=0.005)
    parser.add_argument("--nu-max", type=float, default=0.05)
    parser.add_argument("--test-nus", type=float, nargs="*", default=[0.011, 0.023, 0.041])
    parser.add_argument("--candidate-count", type=int, default=9)
    parser.add_argument("--basis-count", type=int, default=3)
    parser.add_argument("--basis-adam-steps", type=int, default=800)
    parser.add_argument("--basis-lbfgs-steps", type=int, default=80)
    parser.add_argument("--coefficient-steps", type=int, default=200)
    parser.add_argument("--coefficient-lr", type=float, default=2e-2)
    parser.add_argument("--n-interior", type=int, default=1024)
    parser.add_argument("--n-boundary", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    if args.smoke:
        args.output_dir = str(DEFAULT_OUTPUT_ROOT / "gpt_pinn_smoke")
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
        args.test_nus = [0.023]
        args.candidate_count = 3
        args.basis_count = 2
        args.basis_adam_steps = 10
        args.basis_lbfgs_steps = 0
        args.coefficient_steps = 5
        args.n_interior = 64
        args.n_boundary = 16
    seed_everything(args.seed)
    device = torch.device(args.device)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    def make_model() -> MLP:
        # The official Burgers code uses four hidden layers of width 20.
        return MLP(hidden_layers=4, width=20).to(device)

    basis_settings = TrainSettings(
        adam_steps=args.basis_adam_steps,
        adam_lr=5e-3,
        lbfgs_steps=args.basis_lbfgs_steps,
        n_interior=args.n_interior,
        n_boundary=args.n_boundary,
        eval_every=max(1, args.basis_adam_steps // 4),
    )
    coefficient_settings = CoefficientSettings(
        steps=args.coefficient_steps,
        lr=args.coefficient_lr,
        n_interior=args.n_interior,
        n_boundary=args.n_boundary,
    )
    candidates = np.linspace(args.nu_min, args.nu_max, args.candidate_count)
    start = time.perf_counter()
    bases, chosen_nus, greedy_history = greedy_generate_bases(
        candidates,
        args.basis_count,
        device,
        make_model,
        basis_settings,
        coefficient_settings,
        args.seed,
    )
    offline_seconds = time.perf_counter() - start
    for index, basis in enumerate(bases):
        torch.save(basis.state_dict(), output / f"basis_{index}_nu_{chosen_nus[index]:.6f}.pt")

    rows = []
    for test_index, nu in enumerate(args.test_nus):
        start = time.perf_counter()
        gpt_model, final_loss = fit_coefficients(
            bases, nu, device, coefficient_settings, args.seed + 10000 + test_index
        )
        gpt_seconds = time.perf_counter() - start
        rows.append(
            {
                "nu": nu,
                "method": "gpt_coefficients",
                "final_relative_l2": relative_l2(gpt_model, nu, device),
                "final_physics_loss": final_loss,
                "online_seconds": gpt_seconds,
                "trainable_parameters": len(bases),
            }
        )
        seed_everything(args.seed + 1000 + test_index)
        baseline = make_model()
        online_settings = TrainSettings(
            adam_steps=args.coefficient_steps,
            adam_lr=5e-3,
            lbfgs_steps=0,
            n_interior=args.n_interior,
            n_boundary=args.n_boundary,
            eval_every=max(1, args.coefficient_steps),
        )
        baseline, history, seconds = train_model(
            baseline, BurgersProblem(nu, device), online_settings, args.seed + 10000 + test_index
        )
        rows.append(
            {
                "nu": nu,
                "method": "random_full_pinn",
                "final_relative_l2": relative_l2(baseline, nu, device),
                "final_physics_loss": history[-1]["loss"],
                "online_seconds": seconds,
                "trainable_parameters": sum(parameter.numel() for parameter in baseline.parameters()),
            }
        )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "method": "GPT-PINN",
        "chosen_basis_nus": chosen_nus,
        "offline_seconds": offline_seconds,
        "greedy_history": greedy_history,
        "mean_final_relative_l2": {
            method: float(np.mean([row["final_relative_l2"] for row in rows if row["method"] == method]))
            for method in ("gpt_coefficients", "random_full_pinn")
        },
    }
    (output / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
