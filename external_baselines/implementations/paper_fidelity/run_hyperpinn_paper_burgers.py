from __future__ import annotations

"""Paper-shaped HyperPINN Burgers fidelity and tuning run.

This runner uses the exact network sizes reported in the HyperPINN paper and
the paper's viscosity interval and boundary/initial dataset size.  Because the
paper does not publish an optimizer-step or collocation-count budget, both are
explicit run arguments and the result is treated as a faithful-shape
reproduction rather than an official-code reproduction.
"""

import argparse
import csv
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

IMPLEMENTATIONS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IMPLEMENTATIONS_ROOT / "metapinn_reproduction"))

from metapinn.burgers import BurgersProblem
from metapinn.p2inn import ConcatenatedPINN, FixedParameterModel, HyperPINN
from metapinn.train import seed_everything


EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    EXTERNAL_ROOT
    / "results"
    / "new_runs"
    / "paper_fidelity"
    / "hyperpinn_burgers"
)
DEFAULT_REFERENCE = (
    EXTERNAL_ROOT / "data" / "paper_fidelity" / "hyperpinn_burgers"
)
PAPER_MSE = {
    "small_pinn": 3.0e-4,
    "large_pinn": 2.3e-5,
    "hyperpinn": 1.9e-5,
}


class PaperHyperPINN(HyperPINN):
    """HyperPINN architecture reported in Table 1 of the original paper."""

    def __init__(self, initialization: str = "generated_target") -> None:
        nn.Module.__init__(self)
        self.target_sizes = [2, *([8] * 6), 1]
        self.target_parameter_count = sum(
            out_features * in_features + out_features
            for in_features, out_features in zip(
                self.target_sizes[:-1], self.target_sizes[1:]
            )
        )
        if self.target_parameter_count != 393:
            raise RuntimeError("paper HyperPINN target must contain 393 parameters")
        sizes = [1, 32, 32, 32, 16, self.target_parameter_count]
        layers: list[nn.Module] = []
        for index, (in_features, out_features) in enumerate(
            zip(sizes[:-1], sizes[1:])
        ):
            layer = nn.Linear(in_features, out_features)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            if index < len(sizes) - 2:
                layers.append(nn.Tanh())
        self.hypernetwork = nn.Sequential(*layers)
        if sum(parameter.numel() for parameter in self.parameters()) != 9385:
            raise RuntimeError("paper HyperPINN hypernetwork must contain 9385 parameters")
        if initialization == "generated_target":
            self._initialize_generated_target()
        elif initialization != "xavier":
            raise ValueError(f"unknown initialization: {initialization}")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--task-batch-size", type=int, default=4)
    parser.add_argument("--n-interior", type=int, default=1000)
    parser.add_argument("--n-boundary", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--initial-weight", type=float, default=1.0)
    parser.add_argument("--boundary-weight", type=float, default=1.0)
    parser.add_argument("--nu-min", type=float, default=0.001)
    parser.add_argument("--nu-max", type=float, default=0.1)
    parser.add_argument(
        "--initialization",
        choices=("generated_target", "xavier"),
        default="generated_target",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("small_pinn", "large_pinn", "hyperpinn"),
        default=("small_pinn", "large_pinn", "hyperpinn"),
    )
    parser.add_argument(
        "--validation-nus",
        nargs="+",
        type=float,
        default=(0.002, 0.007, 0.02, 0.05, 0.085),
    )
    parser.add_argument(
        "--test-nus",
        nargs="+",
        type=float,
        default=(0.003, 0.01, 0.03, 0.07, 0.095),
    )
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument(
        "--checkpoint-selection",
        choices=("best_validation", "final"),
        default="best_validation",
        help="Select checkpoints using validation viscosities only; never inspect test viscosities.",
    )
    parser.add_argument("--reference-dir", default=str(DEFAULT_REFERENCE))
    parser.add_argument(
        "--load-checkpoint-dir",
        help="Evaluate paper-shaped checkpoints from this directory without retraining.",
    )
    parser.add_argument(
        "--resume-checkpoint-dir",
        help="Load paper-shaped checkpoints from this directory, then run the requested additional steps.",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def make_model(method: str, initialization: str) -> nn.Module:
    if method == "small_pinn":
        model = ConcatenatedPINN(width=8, hidden_layers=6)
        expected = 401
    elif method == "large_pinn":
        model = ConcatenatedPINN(width=32, hidden_layers=10)
        expected = 9665
    else:
        model = PaperHyperPINN(initialization=initialization)
        expected = 9385
    actual = sum(parameter.numel() for parameter in model.parameters())
    if actual != expected:
        raise RuntimeError(f"{method} parameter count {actual} != paper count {expected}")
    return model


@lru_cache(maxsize=64)
def evaluation_arrays(
    nu: float, reference_dir: str
) -> tuple[np.ndarray, np.ndarray]:
    path = Path(reference_dir) / f"burgers_nu_{nu:.6f}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"missing paper-fidelity reference {path}; run burgers_reference.py first"
        )
    with np.load(path) as data:
        x = np.asarray(data["x"], dtype=np.float64)
        t = np.asarray(data["t"], dtype=np.float64)
        solution = np.asarray(data["solution"], dtype=np.float64)
    if solution.shape != (t.size, x.size):
        raise ValueError(f"invalid reference shape in {path}: {solution.shape}")
    xx, tt = np.meshgrid(x, t, indexing="xy")
    points = np.column_stack((xx.reshape(-1), tt.reshape(-1)))
    return points, solution.reshape(-1)


def metrics(
    model: nn.Module,
    nu: float,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[float, float]:
    points, reference = evaluation_arrays(nu, str(Path(args.reference_dir).resolve()))
    fixed = FixedParameterModel(model, nu, args.nu_min, args.nu_max)
    with torch.inference_mode():
        prediction = (
            fixed(torch.as_tensor(points, dtype=torch.float32, device=device))
            .cpu()
            .numpy()
            .reshape(-1)
        )
    return (
        float(np.mean(np.square(prediction - reference))),
        float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference)),
    )


def validation_metrics(
    model: nn.Module, args: argparse.Namespace, device: torch.device
) -> dict[str, float]:
    rows = [metrics(model, nu, args, device) for nu in args.validation_nus]
    return {
        "validation_mean_mse": float(np.mean([row[0] for row in rows])),
        "validation_mean_relative_l2": float(np.mean([row[1] for row in rows])),
    }


def train(
    model: nn.Module, args: argparse.Namespace, device: torch.device
) -> tuple[
    list[dict[str, float]],
    float,
    int | None,
    dict[str, torch.Tensor],
    dict[str, float],
]:
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    history: list[dict[str, float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_record: dict[str, float] | None = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for step in range(args.steps):
        viscosities = rng.uniform(args.nu_min, args.nu_max, args.task_batch_size)
        task_losses: list[torch.Tensor] = []
        for viscosity in viscosities:
            problem = BurgersProblem(float(viscosity), device)
            batch = problem.sample(args.n_interior, args.n_boundary, generator)
            fixed = FixedParameterModel(
                model, float(viscosity), args.nu_min, args.nu_max
            )
            components = problem.losses(fixed, batch)
            task_losses.append(
                components["pde"]
                + args.initial_weight * components["initial"]
                + args.boundary_weight * components["boundary"]
            )
        loss = torch.stack(task_losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (
            step == 0
            or (step + 1) % args.eval_every == 0
            or step + 1 == args.steps
        ):
            record = {
                "step": float(step + 1),
                "loss": float(loss.detach()),
                "elapsed_seconds": float(time.perf_counter() - started),
                **validation_metrics(model, args, device),
            }
            history.append(record)
            if (
                best_record is None
                or record["validation_mean_mse"]
                < best_record["validation_mean_mse"]
            ):
                best_record = dict(record)
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    if best_state is None or best_record is None:
        raise RuntimeError("training completed without a validation checkpoint")
    return history, time.perf_counter() - started, peak, best_state, best_record


def main() -> int:
    args = arguments()
    if args.smoke:
        args.steps = 2
        args.task_batch_size = 2
        args.n_interior = 32
        args.n_boundary = 20
        args.eval_every = 1
        args.validation_nus = [0.02]
        args.test_nus = [0.03]
    if not 0 < args.nu_min < args.nu_max:
        raise ValueError("expected 0 < nu-min < nu-max")
    if any(
        not args.nu_min <= nu <= args.nu_max
        for nu in [*args.validation_nus, *args.test_nus]
    ):
        raise ValueError("validation and test viscosities must lie in the paper interval")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )
    device = torch.device(args.device)
    rows: list[dict[str, object]] = []
    histories: dict[str, list[dict[str, float]]] = {}
    run_metadata: dict[str, dict[str, object]] = {}

    for method in args.methods:
        seed_everything(args.seed)
        model = make_model(method, args.initialization).to(device)
        if args.load_checkpoint_dir and args.resume_checkpoint_dir:
            raise ValueError("choose only one of load-checkpoint-dir/resume-checkpoint-dir")
        if args.load_checkpoint_dir:
            checkpoint = Path(args.load_checkpoint_dir).resolve() / f"{method}.pt"
            model.load_state_dict(
                torch.load(checkpoint, map_location=device, weights_only=True),
                strict=True,
            )
            history, seconds, peak, best_record = [], 0.0, None, None
        else:
            if args.resume_checkpoint_dir:
                checkpoint = (
                    Path(args.resume_checkpoint_dir).resolve() / f"{method}.pt"
                )
                model.load_state_dict(
                    torch.load(checkpoint, map_location=device, weights_only=True),
                    strict=True,
                )
            history, seconds, peak, best_state, best_record = train(
                model, args, device
            )
            final_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(final_state, output / f"{method}_final.pt")
            torch.save(best_state, output / f"{method}_best_validation.pt")
            if args.checkpoint_selection == "best_validation":
                model.load_state_dict(best_state, strict=True)
            torch.save(model.state_dict(), output / f"{method}.pt")
        histories[method] = history
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        run_metadata[method] = {
            "parameters": parameter_count,
            "train_seconds": seconds,
            "peak_cuda_memory_bytes": peak,
            "checkpoint_selection": (
                "loaded_checkpoint"
                if args.load_checkpoint_dir
                else args.checkpoint_selection
            ),
            "best_validation_record": best_record,
        }
        for nu in args.test_nus:
            mse, relative_l2 = metrics(model, nu, args, device)
            rows.append(
                {
                    "method": method,
                    "seed": args.seed,
                    "nu": nu,
                    "mse": mse,
                    "relative_l2": relative_l2,
                }
            )

    with (output / "test_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregates: dict[str, dict[str, float]] = {}
    for method in args.methods:
        selected = [row for row in rows if row["method"] == method]
        mean_mse = float(np.mean([float(row["mse"]) for row in selected]))
        aggregates[method] = {
            "mean_mse": mean_mse,
            "mean_relative_l2": float(
                np.mean([float(row["relative_l2"]) for row in selected])
            ),
            "paper_reported_mse": PAPER_MSE[method],
            "mse_ratio_to_paper": mean_mse / PAPER_MSE[method],
        }
    fidelity = {
        "within_one_order_of_paper": {
            method: aggregates[method]["mse_ratio_to_paper"] <= 10.0
            for method in args.methods
        },
        "hyper_beats_small": (
            aggregates.get("hyperpinn", {}).get("mean_mse", float("inf"))
            < aggregates.get("small_pinn", {}).get("mean_mse", float("-inf"))
            if {"hyperpinn", "small_pinn"}.issubset(aggregates)
            else None
        ),
    }
    summary = {
        "status": "paper-shaped independent reproduction; paper optimizer budget unavailable",
        "paper_protocol": {
            "nu_interval": [0.001, 0.1],
            "boundary_initial_points": 100,
            "target_parameters": 393,
            "hypernetwork_parameters": 9385,
            "small_pinn_parameters": 401,
            "large_pinn_parameters": 9665,
        },
        "config": vars(args),
        "run_metadata": run_metadata,
        "aggregates": aggregates,
        "fidelity_checks": fidelity,
        "histories": histories,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
