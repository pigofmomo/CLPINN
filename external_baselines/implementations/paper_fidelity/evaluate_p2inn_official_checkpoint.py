from __future__ import annotations

"""Evaluate the authors' frozen P2INN checkpoint without modifying their repo.

The official repository ships the range-1--5, Gaussian-pi/2, seed-0 checkpoint
trained jointly on all six equation types, but not the generated CSV dataset.
This evaluator reconstructs the official 1D CDR test split and reference
solutions from the repository's own data generation functions, then reports
the same mean absolute and relative errors as the pre-trained P2INN column in
Table 10 of the paper.
"""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch import nn


EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = EXTERNAL_ROOT.parent
OFFICIAL_ROOT = EXTERNAL_ROOT / "official_sources" / "P2INN_ICML2024"
DEFAULT_CHECKPOINT = (
    OFFICIAL_ROOT
    / "param"
    / "gauss_pi_2"
    / "checkpoint_all_5_0"
    / "P2INN_20000.pt"
)
DEFAULT_OUTPUT = (
    EXTERNAL_ROOT
    / "results"
    / "new_runs"
    / "paper_fidelity"
    / "p2inn_official_checkpoint_seed0"
)
PAPER_TABLE_10_PRETRAINED_RANGE_1_5 = {
    "convection": {"mean_absolute_error": 0.0174, "mean_relative_l2": 0.0316},
    "diffusion": {"mean_absolute_error": 0.0764, "mean_relative_l2": 0.1694},
    "reaction": {"mean_absolute_error": 0.0126, "mean_relative_l2": 0.0229},
    "convection_diffusion": {
        "mean_absolute_error": 0.0443,
        "mean_relative_l2": 0.0897,
    },
    "reaction_diffusion": {
        "mean_absolute_error": 0.0586,
        "mean_relative_l2": 0.1015,
    },
    "convection_diffusion_reaction": {
        "mean_absolute_error": 0.0315,
        "mean_relative_l2": 0.0508,
    },
}


class OfficialP2INNPhase1(nn.Module):
    """Exact module names and tensor shapes from the frozen official model.py."""

    def __init__(self) -> None:
        super().__init__()
        self.param_enc_layer_1 = nn.Linear(3, 150)
        self.param_enc_layer_2 = nn.Linear(150, 150)
        self.param_enc_layer_3 = nn.Linear(150, 150)
        self.param_enc_layer_4 = nn.Linear(150, 50)
        self.coord_enc_layer_1 = nn.Linear(2, 50)
        self.coord_enc_layer_2 = nn.Linear(50, 50)
        self.coord_enc_layer_3 = nn.Linear(50, 50)
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU(inplace=False)
        self.dec_layer_1 = nn.Linear(100, 50)
        self.dec_layer_2 = nn.Linear(50, 50)
        self.dec_layer_3 = nn.Linear(50, 50)
        self.dec_layer_4 = nn.Linear(50, 50)
        self.dec_layer_5 = nn.Linear(50, 50)
        self.dec_layer_6 = nn.Linear(50, 50)
        self.last_layer = nn.Linear(50, 1)
        self.modvec = nn.Linear(5, 50)

    def forward(self, equation: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        parameter_features = self.tanh(self.param_enc_layer_1(equation))
        parameter_features = self.tanh(self.param_enc_layer_2(parameter_features))
        parameter_features = self.tanh(self.param_enc_layer_3(parameter_features))
        parameter_features = self.param_enc_layer_4(parameter_features)
        coordinate_features = self.tanh(self.coord_enc_layer_1(coordinates))
        coordinate_features = self.tanh(self.coord_enc_layer_2(coordinate_features))
        coordinate_features = self.tanh(self.coord_enc_layer_3(coordinate_features))

        hidden_1 = self.relu(
            self.dec_layer_1(torch.cat((parameter_features, coordinate_features), dim=1))
        )
        hidden_2 = self.relu(self.dec_layer_2(hidden_1))
        hidden_3 = self.relu(self.dec_layer_3(hidden_2) + hidden_1)
        hidden_4 = self.relu(self.dec_layer_4(hidden_3) + hidden_2)
        hidden_5 = self.relu(self.dec_layer_5(hidden_4) + hidden_3)
        modulation = self.modvec(torch.cat((equation, coordinates), dim=1))
        hidden_6 = self.tanh(self.dec_layer_6(hidden_5) + hidden_4 + modulation)
        return self.last_layer(hidden_6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--coefficient-range", type=int, default=5)
    parser.add_argument("--x-grid", type=int, default=256)
    parser.add_argument("--t-grid", type=int, default=100)
    parser.add_argument("--n-collocation", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4096)
    return parser.parse_args()


def load_official_systems() -> ModuleType:
    path = OFFICIAL_ROOT / "data_gen" / "systems.py"
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("p2inn_official_systems", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load official systems module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_test_split(
    x_grid: int, t_grid: int, n_collocation: int, n_test: int
) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 2.0 * np.pi, x_grid, endpoint=False).reshape(-1, 1)
    t = np.linspace(0.0, 1.0, t_grid).reshape(-1, 1)
    interior_x, interior_t = np.meshgrid(x[1:], t[1:])
    coordinates = np.column_stack((interior_x.reshape(-1), interior_t.reshape(-1)))
    rng = np.random.RandomState(0)
    train_indices = rng.choice(coordinates.shape[0], n_collocation, replace=False)
    complement = list(set(range(coordinates.shape[0])) - set(train_indices))
    test_indices = rng.choice(complement, n_test, replace=False)
    return coordinates[test_indices], test_indices


def equation_parameters(method: str, coefficient_range: int) -> list[tuple[int, int, int]]:
    values = range(1, coefficient_range + 1)
    if method == "convection":
        return [(value, 0, 0) for value in values]
    if method == "diffusion":
        return [(0, value, 0) for value in values]
    if method == "reaction":
        return [(0, 0, value) for value in values]
    if method == "convection_diffusion":
        return [(beta, nu, 0) for beta in values for nu in values]
    if method == "reaction_diffusion":
        return [(0, nu, rho) for nu in values for rho in values]
    if method == "convection_diffusion_reaction":
        return [
            (beta, nu, rho)
            for beta in values
            for nu in values
            for rho in values
        ]
    raise ValueError(f"unknown equation type: {method}")


def reference_solution(
    systems: ModuleType,
    method: str,
    beta: int,
    nu: int,
    rho: int,
    x_grid: int,
    t_grid: int,
) -> np.ndarray:
    initial_condition = "gauss_pi_2"
    if method in {"convection", "diffusion", "convection_diffusion"}:
        _, solution = systems.convection_diffusion_discrete_solution(
            initial_condition, nu, beta, 0, x_grid, t_grid
        )
    elif method == "reaction":
        _, solution = systems.reaction_solution(
            initial_condition, rho, x_grid, t_grid
        )
    elif method == "reaction_diffusion":
        _, solution = systems.reaction_diffusion_discrete_solution(
            initial_condition, nu, rho, x_grid, t_grid
        )
    else:
        _, solution = systems.convection_diffusion_reaction_discrete_solution(
            initial_condition, beta, nu, rho, x_grid, t_grid
        )
    return np.asarray(solution)[1:, 1:].reshape(-1)


def predict(
    model: nn.Module,
    coordinates: np.ndarray,
    equation: tuple[int, int, int],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, coordinates.shape[0], batch_size):
            batch = torch.as_tensor(
                coordinates[start : start + batch_size],
                dtype=torch.float32,
                device=device,
            )
            parameters = torch.tensor(
                equation, dtype=torch.float32, device=device
            ).repeat(batch.shape[0], 1)
            predictions.append(model(parameters, batch).cpu().numpy().reshape(-1))
    return np.concatenate(predictions)


def main() -> int:
    args = parse_args()
    if args.coefficient_range != 5:
        raise ValueError("paper-fidelity checkpoint audit currently requires range 1--5")
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model = OfficialP2INNPhase1().to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    systems = load_official_systems()
    coordinates, test_indices = official_test_split(
        args.x_grid, args.t_grid, args.n_collocation, args.n_test
    )

    rows: list[dict[str, object]] = []
    aggregate: dict[str, dict[str, float]] = {}
    for method in PAPER_TABLE_10_PRETRAINED_RANGE_1_5:
        for beta, nu, rho in equation_parameters(method, args.coefficient_range):
            full_reference = reference_solution(
                systems, method, beta, nu, rho, args.x_grid, args.t_grid
            )
            reference = full_reference[test_indices]
            prediction = predict(
                model, coordinates, (beta, nu, rho), device, args.batch_size
            )
            rows.append(
                {
                    "equation_type": method,
                    "beta": beta,
                    "nu": nu,
                    "rho": rho,
                    "absolute_error": float(np.mean(np.abs(prediction - reference))),
                    "relative_l2": float(
                        np.linalg.norm(prediction - reference)
                        / np.linalg.norm(reference)
                    ),
                }
            )
        selected = [row for row in rows if row["equation_type"] == method]
        measured = {
            "mean_absolute_error": float(
                np.mean([float(row["absolute_error"]) for row in selected])
            ),
            "mean_relative_l2": float(
                np.mean([float(row["relative_l2"]) for row in selected])
            ),
        }
        paper = PAPER_TABLE_10_PRETRAINED_RANGE_1_5[method]
        aggregate[method] = measured | {
            "paper_mean_absolute_error": paper["mean_absolute_error"],
            "paper_mean_relative_l2": paper["mean_relative_l2"],
            "absolute_error_ratio_to_paper": (
                measured["mean_absolute_error"] / paper["mean_absolute_error"]
            ),
            "relative_l2_ratio_to_paper": (
                measured["mean_relative_l2"] / paper["mean_relative_l2"]
            ),
        }

    with (output / "per_equation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "official checkpoint, locally reconstructed official test split",
        "paper_reference": "Table 10, pre-trained P2INN column, range 1--5",
        "official_source_commit": "c142193e0372fce1eeb98358158c4bd696464d6a",
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
        "device": str(device),
        "config": vars(args),
        "aggregates": aggregate,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
