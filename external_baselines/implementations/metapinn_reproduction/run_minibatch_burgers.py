from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from metapinn.burgers import BurgersBatch, BurgersProblem, cole_hopf_reference
from metapinn.model import MLP
from metapinn.train import relative_l2, seed_everything

EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = EXTERNAL_ROOT / "results" / "new_runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-parameter Burgers full-batch versus mini-batch ablation"
    )
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_OUTPUT_ROOT / "reviewer_minibatch_burgers")
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nu", type=float, default=0.02)
    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=50)
    parser.add_argument("--n-interior", type=int, default=5000)
    parser.add_argument("--n-boundary", type=int, default=600)
    parser.add_argument("--adam-steps", type=int, default=20000)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[500, 1000],
        help="Interior mini-batch sizes; full-batch is included unless explicitly skipped.",
    )
    parser.add_argument(
        "--skip-full-batch",
        action="store_true",
        help=(
            "Reviewer-only: run only the requested mini-batches. The default "
            "remains the historical full-batch plus mini-batch comparison."
        ),
    )
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def apply_smoke(args: argparse.Namespace) -> None:
    args.output_dir = str(DEFAULT_OUTPUT_ROOT / "reviewer_minibatch_burgers_smoke")
    args.nu = 0.02
    args.n_interior = 128
    args.n_boundary = 32
    args.adam_steps = 4
    args.batch_sizes = [32]
    args.eval_every = 2


def fixed_pool(problem: BurgersProblem, args: argparse.Namespace) -> BurgersBatch:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + 101)
    return problem.sample(args.n_interior, args.n_boundary, generator)


def validate_reference(nu: float) -> float:
    """Reject truncated Cole--Hopf evaluations that violate the max principle."""
    x = np.linspace(-1.0, 1.0, 101)
    t = np.linspace(0.0, 1.0, 21)
    xx, tt = np.meshgrid(x, t)
    values = cole_hopf_reference(nu, xx.ravel(), tt.ravel())
    maximum = float(np.max(np.abs(values)))
    if not np.all(np.isfinite(values)) or maximum > 1.01:
        raise SystemExit(
            "Cole-Hopf reference is numerically unstable for this viscosity "
            f"(max |u|={maximum:.3e}); use a stable viscosity or numerical truth."
        )
    return maximum


def clone_batch(batch: BurgersBatch) -> BurgersBatch:
    return BurgersBatch(
        interior=batch.interior.detach().clone().requires_grad_(True),
        initial_x=batch.initial_x.detach().clone(),
        boundary=batch.boundary.detach().clone(),
    )


def draw_batch(
    pool: BurgersBatch,
    interior_size: int,
    generator: torch.Generator,
) -> BurgersBatch:
    n_interior = len(pool.interior)
    if interior_size >= n_interior:
        return clone_batch(pool)
    # Standard stochastic mini-batching: sampling with replacement keeps the
    # indexing cost proportional to the batch rather than permuting the whole
    # collocation pool at every optimizer step.
    interior_indices = torch.randint(
        n_interior,
        (interior_size,),
        generator=generator,
        device="cpu",
    ).to(pool.interior.device)
    boundary_fraction = interior_size / n_interior
    initial_size = max(1, int(round(len(pool.initial_x) * boundary_fraction)))
    boundary_size = max(1, int(round(len(pool.boundary) * boundary_fraction)))
    initial_indices = torch.randint(
        len(pool.initial_x),
        (initial_size,),
        generator=generator,
        device="cpu",
    ).to(pool.initial_x.device)
    boundary_indices = torch.randint(
        len(pool.boundary),
        (boundary_size,),
        generator=generator,
        device="cpu",
    ).to(pool.boundary.device)
    return BurgersBatch(
        interior=pool.interior.detach()[interior_indices].clone().requires_grad_(True),
        initial_x=pool.initial_x[initial_indices].detach().clone(),
        boundary=pool.boundary[boundary_indices].detach().clone(),
    )


def train_one(
    label: str,
    initial_state: dict[str, torch.Tensor],
    problem: BurgersProblem,
    pool: BurgersBatch,
    args: argparse.Namespace,
    interior_batch_size: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    seed_everything(args.seed)
    model = MLP(
        hidden_layers=args.hidden_layers,
        width=args.width,
    ).to(problem.device)
    model.load_state_dict(copy.deepcopy(initial_state))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.adam_lr)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + 1009)
    if problem.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(problem.device)
        torch.cuda.synchronize(problem.device)
    started = time.perf_counter()
    history: list[dict[str, object]] = []

    for step in range(1, args.adam_steps + 1):
        batch = draw_batch(pool, interior_batch_size, generator)
        optimizer.zero_grad(set_to_none=True)
        losses = problem.losses(model, batch)
        total = sum(losses.values())
        total.backward()
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.adam_steps:
            if problem.device.type == "cuda":
                torch.cuda.synchronize(problem.device)
            history.append(
                {
                    "method": label,
                    "step": step,
                    "batch_loss": float(total.detach().cpu()),
                    "relative_l2": relative_l2(model, problem.nu, problem.device),
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )

    if problem.device.type == "cuda":
        torch.cuda.synchronize(problem.device)
    elapsed = time.perf_counter() - started
    training_peak_memory = (
        int(torch.cuda.max_memory_allocated(problem.device))
        if problem.device.type == "cuda"
        else None
    )
    if problem.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(problem.device)
    evaluation_batch = clone_batch(pool)
    final_losses = problem.losses(model, evaluation_batch)
    final_relative_l2 = relative_l2(model, problem.nu, problem.device)
    evaluation_peak_memory = (
        int(torch.cuda.max_memory_allocated(problem.device))
        if problem.device.type == "cuda"
        else None
    )
    summary = {
        "method": label,
        "seed": args.seed,
        "nu": args.nu,
        "interior_pool_size": len(pool.interior),
        "interior_batch_size": interior_batch_size,
        "initial_batch_size": (
            len(pool.initial_x)
            if interior_batch_size >= len(pool.interior)
            else max(1, int(round(len(pool.initial_x) * interior_batch_size / len(pool.interior))))
        ),
        "boundary_batch_size": (
            len(pool.boundary)
            if interior_batch_size >= len(pool.interior)
            else max(1, int(round(len(pool.boundary) * interior_batch_size / len(pool.interior))))
        ),
        "adam_steps": args.adam_steps,
        "elapsed_seconds": elapsed,
        "peak_cuda_memory_bytes": (
            max(training_peak_memory, evaluation_peak_memory)
            if training_peak_memory is not None
            else None
        ),
        "training_peak_cuda_memory_bytes": training_peak_memory,
        "full_evaluation_peak_cuda_memory_bytes": evaluation_peak_memory,
        "final_relative_l2": final_relative_l2,
        "final_full_pool_pde_loss": float(final_losses["pde"].detach().cpu()),
        "final_full_pool_initial_loss": float(final_losses["initial"].detach().cpu()),
        "final_full_pool_boundary_loss": float(final_losses["boundary"].detach().cpu()),
    }
    return summary, history


def main() -> None:
    args = parse_args()
    if args.smoke:
        apply_smoke(args)
    if args.n_interior <= 0 or args.n_boundary <= 1 or args.adam_steps <= 0:
        raise SystemExit("point counts and Adam steps must be positive")
    device = torch.device(args.device)
    seed_everything(args.seed)
    reference_max_abs = validate_reference(args.nu)
    problem = BurgersProblem(args.nu, device)
    pool = fixed_pool(problem, args)
    initial_model = MLP(
        hidden_layers=args.hidden_layers,
        width=args.width,
    ).to(device)
    initial_state = copy.deepcopy(initial_model.state_dict())
    candidates = [*args.batch_sizes]
    if not args.skip_full_batch:
        candidates.insert(0, args.n_interior)
    candidates = list(dict.fromkeys(int(value) for value in candidates))
    if any(value <= 0 for value in candidates):
        raise SystemExit("batch sizes must be positive")

    summaries: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    for size in candidates:
        effective = min(size, args.n_interior)
        label = "full_batch" if effective == args.n_interior else f"mini_batch_{effective}"
        summary, history = train_one(
            label,
            initial_state,
            problem,
            pool,
            args,
            effective,
        )
        summaries.append(summary)
        curves.extend(history)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.update(
        {
            "device_effective": str(device),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "comparison_rule": "same fixed collocation pool, initial weights, Adam steps, and learning rate",
            "mini_batch_sampling": "independent uniform sampling with replacement",
            "reference_max_abs_validation": reference_max_abs,
        }
    )
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
