#!/usr/bin/env python3
"""Capacity-matched P2INN mechanism adaptation for four PINN_cl PDE cases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

import cl_pinn as dde
import cl_pinn.config as cfg
from cl_pinn.experiment_config import (
    configure_model_from_global_config,
    reset_global_config,
)
from deepxde.nn.pytorch.nn import NN


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CASES = {
    "burgers": {
        "module": "cl_pinn.experiments.param_pde.Burgers.Burgers_param",
        "config": {
            "num_domain": 5000,
            "num_boundary": 200,
            "num_initial": 400,
            "num_params": 9,
            "layers": [50] * 4,
            "adam_iterations": 20000,
            "lbfgs_iterations": 20000,
        },
        "coord_dim": 2,
        "param_dim": 1,
        "output_dim": 1,
        "parameter_columns": ["p"],
        "metric_columns": ["mse", "relative_l2", "max_absolute_error", "mean_residual"],
    },
    "allen_cahn": {
        "module": "cl_pinn.experiments.param_pde.Allen-Cahn.Allen_Cahn_param",
        "config": {
            "num_domain": 10000,
            "num_boundary": 0,
            "num_initial": 0,
            "num_params": 9,
            "layers": [50] * 4,
            "adam_iterations": 20000,
            "lbfgs_iterations": 10000,
        },
        "coord_dim": 2,
        "param_dim": 2,
        "output_dim": 1,
        "parameter_columns": ["nu", "rho"],
        "metric_columns": ["mse", "relative_l2", "max_absolute_error", "mean_residual"],
    },
    "kovasznay": {
        "module": "cl_pinn.experiments.param_pde.Kovasznay.Kovasznay_flow_param",
        "config": {
            "num_domain": 3000,
            "num_boundary": 400,
            "num_params": 10,
            "layers": [50] * 4,
            "adam_iterations": 10000,
            "lbfgs_iterations": 10000,
        },
        "coord_dim": 2,
        "param_dim": 1,
        "output_dim": 3,
        "parameter_columns": ["Re"],
        "metric_columns": [
            "mse_u",
            "mse_v",
            "mse_p",
            "relative_l2_u",
            "relative_l2_v",
            "relative_l2_p",
            "max_absolute_error_u",
            "max_absolute_error_v",
            "max_absolute_error_p",
            "mean_residual",
        ],
    },
    "poisson": {
        "module": "cl_pinn.experiments.param_pde.Poisson.poisson2d_param",
        "config": {
            "num_domain": 5000,
            "num_params": 81,
            "layers": [30] * 5,
            "adam_iterations": 20000,
            "lbfgs_iterations": 20000,
        },
        "coord_dim": 2,
        "param_dim": 4,
        "output_dim": 1,
        "parameter_columns": ["mu1", "mu2", "k", "A"],
        "metric_columns": ["mse", "relative_l2", "max_absolute_error", "mean_residual"],
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class GeneralP2INN(NN):
    """P2INN encoders, residual decoder and modulation for arbitrary PDE I/O."""

    def __init__(
        self,
        coord_dim: int,
        param_dim: int,
        output_dim: int,
        width: int,
        encoder_width: int,
    ) -> None:
        super().__init__()
        self.coord_dim = coord_dim
        self.param_dim = param_dim
        self.output_dim = output_dim
        self.width = width
        self.encoder_width = encoder_width
        self.param_encoder = nn.Sequential(
            nn.Linear(param_dim, encoder_width),
            nn.Tanh(),
            nn.Linear(encoder_width, encoder_width),
            nn.Tanh(),
            nn.Linear(encoder_width, width),
        )
        self.coord_encoder = nn.Sequential(
            nn.Linear(coord_dim, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
        )
        self.input_layer = nn.Linear(2 * width, width)
        self.blocks = nn.ModuleList([nn.Linear(width, width) for _ in range(5)])
        self.modulation = nn.Linear(coord_dim + param_dim, width)
        self.output_layer = nn.Linear(width, output_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = inputs
        if self._input_transform is not None:
            features = self._input_transform(inputs)
        coords = features[:, : self.coord_dim]
        params = features[:, self.coord_dim : self.coord_dim + self.param_dim]
        parameter_features = self.param_encoder(params)
        coordinate_features = self.coord_encoder(coords)
        first = torch.relu(
            self.input_layer(torch.cat((parameter_features, coordinate_features), dim=1))
        )
        second = torch.relu(self.blocks[0](first))
        third = torch.relu(self.blocks[1](second) + first)
        fourth = torch.relu(self.blocks[2](third) + second)
        fifth = torch.relu(self.blocks[3](fourth) + third)
        shift = self.modulation(torch.cat((params, coords), dim=1))
        sixth = torch.tanh(self.blocks[4](fifth) + fourth + shift)
        outputs = self.output_layer(sixth)
        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)
        return outputs


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def select_capacity(
    coord_dim: int,
    param_dim: int,
    output_dim: int,
    target_count: int,
) -> tuple[int, int, int]:
    candidates = []
    for width in range(4, 81):
        encoder_width = 2 * width
        model = GeneralP2INN(
            coord_dim, param_dim, output_dim, width, encoder_width
        )
        count = count_parameters(model)
        candidates.append((abs(count - target_count), width, encoder_width, count))
    _, width, encoder_width, count = min(candidates)
    return width, encoder_width, count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--adam-iterations", type=int)
    parser.add_argument("--lbfgs-iterations", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def write_metrics(
    path: Path,
    parameter_columns: list[str],
    metric_columns: list[str],
    rows: list[list[float]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(parameter_columns + metric_columns)
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    spec = CASES[args.case]
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    config = dict(spec["config"])
    if args.adam_iterations is not None:
        config["adam_iterations"] = args.adam_iterations
    if args.lbfgs_iterations is not None:
        config["lbfgs_iterations"] = args.lbfgs_iterations
    if args.smoke:
        config["adam_iterations"] = 2
        config["lbfgs_iterations"] = 1
        args.test_limit = 2

    reset_global_config()
    cfg.random_seed = args.seed
    cfg.set_random_seed(args.seed)
    module = importlib.import_module(str(spec["module"]))
    base_model = module.get_model(
        config,
        x_params_fixed=None,
        param_selected_strategy="uniform",
        max_replay_num_params=None,
    )
    target_parameter_count = count_parameters(base_model.net)
    width, encoder_width, p2inn_parameter_count = select_capacity(
        int(spec["coord_dim"]),
        int(spec["param_dim"]),
        int(spec["output_dim"]),
        target_parameter_count,
    )
    net = GeneralP2INN(
        int(spec["coord_dim"]),
        int(spec["param_dim"]),
        int(spec["output_dim"]),
        width,
        encoder_width,
    )
    net._input_transform = base_model.net._input_transform
    net._output_transform = base_model.net._output_transform
    model = dde.ParamModel(base_model.data, net)
    configure_model_from_global_config(model)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    model.net.to(torch.device(args.device))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    run_dir = output / "run_0_seed_0"
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    module.train_model(config, model, str(run_dir) + "/")
    train_wall_seconds = time.perf_counter() - started
    peak_cuda_memory = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
    )

    parameters = np.asarray(model.data.paramdomain.grid_points)
    if args.test_limit is not None:
        parameters = parameters[: args.test_limit]
    metric_names = ["mse", "l2 relative error", "max absolute error"]
    rows = []
    for parameter in parameters:
        evaluated = module.evaluate_param(model, parameter, metric_names)
        rows.append([float(value) for value in evaluated[0]])
    values = np.asarray(rows, dtype=float)
    parameter_dim = len(spec["parameter_columns"])
    aggregate = [math.nan] * parameter_dim + np.mean(
        values[:, parameter_dim:], axis=0
    ).tolist()
    numeric_rows = rows + [aggregate]
    np.savetxt(
        run_dir / "test_errors.txt",
        np.asarray(numeric_rows),
        header=" ".join(spec["parameter_columns"] + spec["metric_columns"]),
    )
    write_metrics(
        run_dir / "per_parameter_metrics.csv",
        list(spec["parameter_columns"]),
        list(spec["metric_columns"]),
        rows,
    )

    actual_training_rows = (
        int(model.data.train_x.shape[0])
        if getattr(model.data, "train_x", None) is not None
        else None
    )
    summary = {
        "method": "capacity-matched P2INN mechanism adaptation",
        "official_four_case_reproduction": False,
        "case": args.case,
        "seed": args.seed,
        "device": args.device,
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "config": config,
        "capacity_match": {
            "reference_fnn_parameters": target_parameter_count,
            "p2inn_parameters": p2inn_parameter_count,
            "relative_difference": (
                p2inn_parameter_count - target_parameter_count
            )
            / target_parameter_count,
            "latent_width": width,
            "encoder_width": encoder_width,
            "selection_rule": "closest integer width in [4,80], encoder_width=2*width",
        },
        "resources": {
            "train_wall_seconds": train_wall_seconds,
            "peak_cuda_memory_bytes": peak_cuda_memory,
            "actual_training_rows_after_final_resample": actual_training_rows,
            "adam_point_exposure_proxy": (
                config["adam_iterations"] * actual_training_rows
                if actual_training_rows is not None
                else None
            ),
            "lbfgs_closure_evaluations": "not inferred from requested iterations",
        },
        "aggregate_metrics": {
            name: float(value)
            for name, value in zip(
                spec["metric_columns"], np.mean(values[:, parameter_dim:], axis=0)
            )
        },
        "evaluated_parameter_count": len(rows),
        "source_sha256": {
            "runner": sha256(Path(__file__).resolve()),
            "case_module": sha256(Path(module.__file__).resolve()),
        },
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
