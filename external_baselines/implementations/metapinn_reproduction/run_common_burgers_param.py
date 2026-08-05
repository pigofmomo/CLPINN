from __future__ import annotations

"""Train concat/P2INN on the exact Burgers family used by PINN_cl.

PINN_cl names the task parameter ``p`` and uses viscosity ``nu = p / pi``.
The older reproduction scripts use ``nu`` directly, so their published pilot
numbers are not directly comparable with PINN_cl.  This isolated harness keeps
the external methods unchanged but aligns the PDE, parameter interval, test
parameters, random seed and sampling budget.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from metapinn.burgers import BurgersProblem
from metapinn.p2inn import (
    ConcatenatedPINN,
    FixedParameterModel,
    HyperPINN,
    P2INN,
    PaperShapeP2INN,
)
from metapinn.train import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[3]
COMMON_TRUTH_DIR = PROJECT_ROOT / "data" / "cases" / "burgers"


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
    parser.add_argument("--width", type=int, default=50)
    parser.add_argument("--hyper-target-width", type=int, default=8)
    parser.add_argument("--hyper-target-hidden-layers", type=int, default=7)
    parser.add_argument("--hyper-width", type=int, default=8)
    parser.add_argument("--hyper-hidden-layers", type=int, default=7)
    parser.add_argument("--p-min", type=float, default=0.01)
    parser.add_argument("--p-max", type=float, default=1.0)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument(
        "--reference-dir",
        default=str(COMMON_TRUTH_DIR),
        help="PINN_cl numerical reference directory",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("concat", "p2inn", "p2inn_paper", "hyperpinn"),
        default=("concat", "p2inn"),
    )
    return parser.parse_args()


def train(
    model: torch.nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, float]], float, int | None]:
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    history: list[dict[str, float]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for step in range(args.steps):
        task_parameters = rng.uniform(args.p_min, args.p_max, args.task_batch_size)
        losses = []
        for parameter in task_parameters:
            problem = BurgersProblem(float(parameter) / math.pi, device)
            batch = problem.sample(args.n_interior, args.n_boundary, generator)
            fixed = FixedParameterModel(model, float(parameter), args.p_min, args.p_max)
            components = problem.losses(fixed, batch)
            task_loss = (
                components["pde"]
                + args.initial_weight * components["initial"]
                + args.boundary_weight * components["boundary"]
            )
            parameter_weight = math.exp(
                -math.log10(float(parameter)) * args.parameter_weight_exponent
            )
            losses.append(parameter_weight * task_loss)
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
            history.append({"step": float(step + 1), "mean_task_loss": float(loss.detach())})
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return history, elapsed, peak


def common_grid_relative_l2(
    model: torch.nn.Module,
    parameter: float,
    p_min: float,
    p_max: float,
    device: torch.device,
    reference_dir: Path,
) -> float:
    """Use the same 100x200 reference arrays and grid as PINN_cl."""

    reference_path = reference_dir / f"Burgers_nu_{parameter:.2e}.npy"
    reference = np.load(reference_path).reshape(-1)
    x = np.linspace(-1.0, 1.0, 200)
    t = np.linspace(0.0, 1.0, 100)
    xx, tt = np.meshgrid(x, t)
    points = np.column_stack((xx.reshape(-1), tt.reshape(-1)))
    fixed = FixedParameterModel(model, parameter, p_min, p_max)
    with torch.no_grad():
        prediction = (
            fixed(torch.as_tensor(points, dtype=torch.float32, device=device))
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
    return float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def main() -> int:
    args = arguments()
    if args.steps <= 0 or args.task_batch_size <= 0 or args.test_count <= 0:
        raise SystemExit("steps, task-batch-size and test-count must be positive")
    if not 0 < args.p_min < args.p_max:
        raise SystemExit("expected 0 < p-min < p-max")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    test_parameters = np.linspace(args.p_min, args.p_max, args.test_count)
    reference_dir = Path(args.reference_dir).resolve()
    rows: list[dict[str, float | int | str]] = []
    histories: dict[str, list[dict[str, float]]] = {}

    for method in args.methods:
        seed_everything(args.seed)
        if method == "concat":
            model = ConcatenatedPINN(width=args.width, hidden_layers=6)
        elif method == "p2inn":
            model = P2INN(width=args.width, encoder_width=2 * args.width)
        elif method == "p2inn_paper":
            model = PaperShapeP2INN(width=args.width, encoder_width=3 * args.width)
        else:
            model = HyperPINN(
                target_width=args.hyper_target_width,
                target_hidden_layers=args.hyper_target_hidden_layers,
                hyper_width=args.hyper_width,
                hyper_hidden_layers=args.hyper_hidden_layers,
            )
        model = model.to(device)
        history, elapsed, peak = train(model, args, device)
        histories[method] = history
        torch.save(model.state_dict(), output / f"{method}.pt")
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        for parameter in test_parameters:
            rows.append(
                {
                    "method": method,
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
    aggregates = {}
    for method in args.methods:
        values = np.asarray(
            [float(row["relative_l2"]) for row in rows if row["method"] == method]
        )
        aggregates[method] = {
            "mean_relative_l2": float(values.mean()),
            "median_relative_l2": float(np.median(values)),
            "max_relative_l2": float(values.max()),
        }
    run_summary = {
        "protocol": "PINN_cl Burgers: p in [0.01, 1], physical nu=p/pi",
        "config": vars(args),
        "aggregates": aggregates,
        "histories": histories,
    }
    (output / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "aggregates": aggregates}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
