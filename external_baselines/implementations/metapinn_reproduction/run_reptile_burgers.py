from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from metapinn.burgers import BurgersProblem
from metapinn.model import MLP
from metapinn.reptile import ReptileSettings, reptile_train
from metapinn.train import TrainSettings, relative_l2, seed_everything, train_model

EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = EXTERNAL_ROOT / "results" / "new_runs"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NRPINN/Reptile Burgers reproduction")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT / "reptile_pilot"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--nu-min", type=float, default=0.005)
    parser.add_argument("--nu-max", type=float, default=0.05)
    parser.add_argument("--test-nus", type=float, nargs="*", default=[0.011, 0.023, 0.041])
    parser.add_argument("--meta-iterations", type=int, default=300)
    parser.add_argument("--tasks-per-meta-batch", type=int, default=4)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--inner-lr", type=float, default=1e-3)
    parser.add_argument("--meta-step-size", type=float, default=0.25)
    parser.add_argument("--n-interior", type=int, default=512)
    parser.add_argument("--n-boundary", type=int, default=64)
    parser.add_argument("--adapt-steps", type=int, default=200)
    parser.add_argument("--adapt-lbfgs-steps", type=int, default=50)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    if args.smoke:
        args.output_dir = str(DEFAULT_OUTPUT_ROOT / "reptile_smoke")
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
        args.meta_iterations = 3
        args.tasks_per_meta_batch = 2
        args.inner_steps = 2
        args.n_interior = 64
        args.n_boundary = 16
        args.adapt_steps = 3
        args.adapt_lbfgs_steps = 0
        args.test_nus = [0.023]
    seed_everything(args.seed)
    device = torch.device(args.device)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    def make_model() -> MLP:
        return MLP(hidden_layers=5, width=5).to(device)

    meta_model = make_model()
    meta_settings = ReptileSettings(
        meta_iterations=args.meta_iterations,
        tasks_per_meta_batch=args.tasks_per_meta_batch,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        meta_step_size=args.meta_step_size,
        n_interior=args.n_interior,
        n_boundary=args.n_boundary,
    )
    start = time.perf_counter()
    meta_model, meta_history = reptile_train(
        meta_model, args.nu_min, args.nu_max, meta_settings, device, args.seed
    )
    offline_seconds = time.perf_counter() - start
    torch.save(meta_model.state_dict(), output / "reptile_initialization.pt")

    adapt = TrainSettings(
        adam_steps=args.adapt_steps,
        adam_lr=args.inner_lr,
        lbfgs_steps=args.adapt_lbfgs_steps,
        n_interior=args.n_interior,
        n_boundary=args.n_boundary,
        eval_every=max(1, args.adapt_steps // 4),
    )
    rows = []
    for test_index, nu in enumerate(args.test_nus):
        for method in ("random", "reptile"):
            seed_everything(args.seed + 1000 + test_index)
            model = make_model()
            if method == "reptile":
                model.load_state_dict(meta_model.state_dict())
            initial_error = relative_l2(model, nu, device, nx=81, nt=41)
            model, _, seconds = train_model(
                model, BurgersProblem(nu, device), adapt, args.seed + 2000 + test_index
            )
            rows.append(
                {
                    "nu": nu,
                    "method": method,
                    "initial_relative_l2": initial_error,
                    "final_relative_l2": relative_l2(model, nu, device),
                    "adapt_seconds": seconds,
                }
            )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "method": "NRPINN/Reptile-PINN",
        "offline_seconds": offline_seconds,
        "mean_final_relative_l2": {
            method: float(np.mean([row["final_relative_l2"] for row in rows if row["method"] == method]))
            for method in ("random", "reptile")
        },
        "meta_history": meta_history,
    }
    (output / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
