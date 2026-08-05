#!/usr/bin/env python3
"""Capacity-matched HyperPINN mechanism adaptation for four PINN_cl PDE cases."""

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

from run_p2inn_four_pde import CASES, count_parameters


class GeneralHyperPINN(NN):
    """Generate a coordinate-only PINN from each normalized PDE parameter."""

    def __init__(
        self,
        coord_dim: int,
        param_dim: int,
        output_dim: int,
        target_width: int,
        target_hidden_layers: int,
        hyper_width: int,
        hyper_hidden_layers: int,
    ) -> None:
        super().__init__()
        self.coord_dim = coord_dim
        self.param_dim = param_dim
        self.output_dim = output_dim
        self.target_width = target_width
        self.target_hidden_layers = target_hidden_layers
        self.hyper_width = hyper_width
        self.hyper_hidden_layers = hyper_hidden_layers
        self.target_sizes = [
            coord_dim,
            *([target_width] * target_hidden_layers),
            output_dim,
        ]
        self.target_parameter_count = sum(
            out_features * in_features + out_features
            for in_features, out_features in zip(
                self.target_sizes[:-1], self.target_sizes[1:]
            )
        )
        hyper_sizes = [
            param_dim,
            *([hyper_width] * hyper_hidden_layers),
            self.target_parameter_count,
        ]
        modules: list[nn.Module] = []
        for index, (in_features, out_features) in enumerate(
            zip(hyper_sizes[:-1], hyper_sizes[1:])
        ):
            layer = nn.Linear(in_features, out_features)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            modules.append(layer)
            if index < len(hyper_sizes) - 2:
                modules.append(nn.Tanh())
        self.hypernetwork = nn.Sequential(*modules)
        self._initialize_generated_target()

    def _initialize_generated_target(self) -> None:
        initial_parts: list[torch.Tensor] = []
        for in_features, out_features in zip(
            self.target_sizes[:-1], self.target_sizes[1:]
        ):
            weights = torch.empty(out_features, in_features)
            nn.init.xavier_normal_(weights)
            initial_parts.extend((weights.reshape(-1), torch.zeros(out_features)))
        output_layer = self.hypernetwork[-1]
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("HyperPINN output layer must be linear")
        with torch.no_grad():
            nn.init.normal_(output_layer.weight, mean=0.0, std=1e-3)
            output_layer.bias.copy_(torch.cat(initial_parts))

    def _apply_target_batch(
        self,
        coordinates: torch.Tensor,
        flat_parameters: torch.Tensor,
        inverse: torch.Tensor,
    ) -> torch.Tensor:
        hidden = coordinates
        offset = 0
        layer_count = len(self.target_sizes) - 1
        for layer_index, (in_features, out_features) in enumerate(
            zip(self.target_sizes[:-1], self.target_sizes[1:])
        ):
            weight_count = in_features * out_features
            weights = flat_parameters[
                :, offset : offset + weight_count
            ].reshape(-1, out_features, in_features)
            offset += weight_count
            biases = flat_parameters[:, offset : offset + out_features]
            offset += out_features
            if flat_parameters.shape[0] == 1:
                hidden = hidden @ weights[0].transpose(0, 1) + biases[0]
            else:
                hidden = torch.bmm(
                    weights[inverse], hidden.unsqueeze(-1)
                ).squeeze(-1) + biases[inverse]
            if layer_index < layer_count - 1:
                hidden = torch.tanh(hidden)
        return hidden

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = inputs
        if self._input_transform is not None:
            features = self._input_transform(inputs)
        coordinates = features[:, : self.coord_dim]
        parameters = features[
            :, self.coord_dim : self.coord_dim + self.param_dim
        ]

        # PDE residuals differentiate with respect to coordinates, not task
        # parameters. Detaching before unique avoids an unsupported gradient
        # through torch.unique while retaining all network-parameter gradients.
        unique_parameters, inverse = torch.unique(
            parameters.detach(), dim=0, return_inverse=True
        )
        generated = self.hypernetwork(unique_parameters)
        outputs = self._apply_target_batch(coordinates, generated, inverse)
        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)
        return outputs


def select_capacity(
    coord_dim: int,
    param_dim: int,
    output_dim: int,
    target_hidden_layers: int,
    target_count: int,
) -> tuple[int, int, int, int]:
    candidates = []
    hyper_hidden_layers = 2
    for target_width in range(4, 25):
        for hyper_width in range(4, 65):
            model = GeneralHyperPINN(
                coord_dim,
                param_dim,
                output_dim,
                target_width,
                target_hidden_layers,
                hyper_width,
                hyper_hidden_layers,
            )
            count = count_parameters(model)
            candidates.append(
                (
                    abs(count - target_count),
                    target_width,
                    hyper_width,
                    hyper_hidden_layers,
                    count,
                )
            )
    _, target_width, hyper_width, hyper_hidden_layers, count = min(candidates)
    return target_width, hyper_width, hyper_hidden_layers, count


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--adam-iterations", type=int)
    parser.add_argument("--lbfgs-iterations", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--capacity-rule",
        choices=("total_stored", "target_shape"),
        default="total_stored",
        help=(
            "Match total stored parameters (main fair protocol), or keep the "
            "generated coordinate network width equal to the reference FNN "
            "as a larger-capacity diagnostic."
        ),
    )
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
    args = arguments()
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
    reference_count = count_parameters(base_model.net)
    target_hidden_layers = len(config["layers"])
    if args.capacity_rule == "total_stored":
        (
            target_width,
            hyper_width,
            hyper_hidden_layers,
            hyper_count,
        ) = select_capacity(
            int(spec["coord_dim"]),
            int(spec["param_dim"]),
            int(spec["output_dim"]),
            target_hidden_layers,
            reference_count,
        )
        selection_rule = (
            "closest total stored parameter count over target_width=[4,24], "
            "hyper_width=[4,64], two hyper hidden layers"
        )
    else:
        widths = {int(width) for width in config["layers"]}
        if len(widths) != 1:
            raise ValueError(
                "target_shape capacity rule requires equal reference hidden widths"
            )
        target_width = widths.pop()
        hyper_width = 4
        hyper_hidden_layers = 2
        diagnostic_net = GeneralHyperPINN(
            int(spec["coord_dim"]),
            int(spec["param_dim"]),
            int(spec["output_dim"]),
            target_width,
            target_hidden_layers,
            hyper_width,
            hyper_hidden_layers,
        )
        hyper_count = count_parameters(diagnostic_net)
        selection_rule = (
            "diagnostic only: generated coordinate network uses the same hidden "
            "width/depth as the reference FNN; hyper width fixed at minimum 4"
        )
    net = GeneralHyperPINN(
        int(spec["coord_dim"]),
        int(spec["param_dim"]),
        int(spec["output_dim"]),
        target_width,
        target_hidden_layers,
        hyper_width,
        hyper_hidden_layers,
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
    np.savetxt(
        run_dir / "test_errors.txt",
        np.asarray(rows + [aggregate]),
        header=" ".join(spec["parameter_columns"] + spec["metric_columns"]),
    )
    write_metrics(
        run_dir / "per_parameter_metrics.csv",
        list(spec["parameter_columns"]),
        list(spec["metric_columns"]),
        rows,
    )

    actual_rows = (
        int(model.data.train_x.shape[0])
        if getattr(model.data, "train_x", None) is not None
        else None
    )
    summary = {
        "method": (
            "capacity-matched HyperPINN mechanism adaptation"
            if args.capacity_rule == "total_stored"
            else "target-shape-matched HyperPINN capacity diagnostic"
        ),
        "official_four_case_reproduction": False,
        "case": args.case,
        "seed": args.seed,
        "device": args.device,
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "config": config,
        "capacity_match": {
            "reference_fnn_parameters": reference_count,
            "capacity_rule": args.capacity_rule,
            "hyperpinn_parameters": hyper_count,
            "relative_difference": (hyper_count - reference_count) / reference_count,
            "generated_target_parameters": net.target_parameter_count,
            "target_width": target_width,
            "target_hidden_layers": target_hidden_layers,
            "hyper_width": hyper_width,
            "hyper_hidden_layers": hyper_hidden_layers,
            "selection_rule": selection_rule,
        },
        "resources": {
            "train_wall_seconds": train_wall_seconds,
            "peak_cuda_memory_bytes": peak_cuda_memory,
            "actual_training_rows_after_final_resample": actual_rows,
            "adam_point_exposure_proxy": (
                config["adam_iterations"] * actual_rows
                if actual_rows is not None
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
