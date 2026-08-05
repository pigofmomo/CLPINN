#!/usr/bin/env python3
"""Adapt generated target PINNs from a four-PDE capacity-matched HyperPINN."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

import cl_pinn as dde
import cl_pinn.config as cfg
from cl_pinn.data.samplers import FixedSampler
from cl_pinn.experiment_config import (
    configure_model_from_global_config,
    reset_global_config,
)
from deepxde.nn.pytorch.nn import NN

from run_hyperpinn_four_pde import GeneralHyperPINN
from run_p2inn_four_pde import CASES


class GeneratedTargetPINN(NN):
    """Coordinate PINN initialized from one HyperPINN-generated parameter vector."""

    def __init__(
        self,
        coord_dim: int,
        output_dim: int,
        target_sizes: list[int],
        flat_parameters: torch.Tensor,
    ) -> None:
        super().__init__()
        self.coord_dim = coord_dim
        self.output_dim = output_dim
        self.layers = nn.ModuleList(
            nn.Linear(in_features, out_features)
            for in_features, out_features in zip(
                target_sizes[:-1], target_sizes[1:]
            )
        )
        offset = 0
        with torch.no_grad():
            for layer in self.layers:
                weight_count = layer.in_features * layer.out_features
                layer.weight.copy_(
                    flat_parameters[
                        offset : offset + weight_count
                    ].reshape(layer.out_features, layer.in_features)
                )
                offset += weight_count
                layer.bias.copy_(
                    flat_parameters[offset : offset + layer.out_features]
                )
                offset += layer.out_features
        if offset != flat_parameters.numel():
            raise ValueError("generated target parameter count mismatch")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = inputs
        if self._input_transform is not None:
            features = self._input_transform(inputs)
        hidden = features[:, : self.coord_dim]
        for layer in self.layers[:-1]:
            hidden = torch.tanh(layer(hidden))
        outputs = self.layers[-1](hidden)
        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)
        return outputs


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--target-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, nargs="+", default=[25, 50, 100, 250, 500])
    parser.add_argument("--learning-rate", type=float, default=0.001)
    return parser.parse_args()


def checkpoint(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("run_0_seed_*/model-*.pt"))
    if not candidates:
        raise FileNotFoundError(f"missing HyperPINN checkpoint under {run_dir}")
    return candidates[-1]


def metric_row(module, model, parameter: np.ndarray, spec: dict) -> dict[str, float]:
    evaluated = module.evaluate_param(
        model,
        parameter,
        ["mse", "l2 relative error", "max absolute error"],
    )[0]
    parameter_dim = len(spec["parameter_columns"])
    return {
        name: float(value)
        for name, value in zip(
            spec["metric_columns"], evaluated[parameter_dim:]
        )
    }


def main() -> int:
    args = arguments()
    if sorted(set(args.steps)) != args.steps or args.steps[0] <= 0:
        raise ValueError("--steps must be unique, positive and increasing")
    spec = CASES[args.case]
    source = Path(args.source_dir).resolve()
    target_summary_path = Path(args.target_summary).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    source_summary = json.loads(
        (source / "run_summary.json").read_text(encoding="utf-8")
    )
    target_summary = json.loads(target_summary_path.read_text(encoding="utf-8"))
    if source_summary["case"] != args.case or target_summary["case"] != args.case:
        raise ValueError("case mismatch between arguments and summaries")
    targets = target_summary["target_selection"]["targets"]
    config = dict(source_summary["config"])
    capacity = source_summary["capacity_match"]
    module = importlib.import_module(str(spec["module"]))
    source_checkpoint = checkpoint(source)

    reset_global_config()
    cfg.random_seed = int(source_summary["seed"])
    cfg.set_random_seed(int(source_summary["seed"]))
    source_base = module.get_model(
        config,
        x_params_fixed=None,
        param_selected_strategy="uniform",
        max_replay_num_params=None,
    )
    source_net = GeneralHyperPINN(
        int(spec["coord_dim"]),
        int(spec["param_dim"]),
        int(spec["output_dim"]),
        int(capacity["target_width"]),
        int(capacity["target_hidden_layers"]),
        int(capacity["hyper_width"]),
        int(capacity["hyper_hidden_layers"]),
    )
    source_net._input_transform = source_base.net._input_transform
    source_net._output_transform = source_base.net._output_transform
    source_model = dde.ParamModel(source_base.data, source_net)
    configure_model_from_global_config(source_model)
    source_model.restore(str(source_checkpoint))
    device = next(source_net.parameters()).device

    generated_targets: list[torch.Tensor] = []
    for values in targets:
        dummy = torch.zeros(
            (1, int(spec["coord_dim"]) + int(spec["param_dim"])),
            dtype=next(source_net.parameters()).dtype,
            device=device,
        )
        dummy[:, int(spec["coord_dim"]) :] = torch.as_tensor(
            values, dtype=dummy.dtype, device=device
        )
        features = (
            source_net._input_transform(dummy)
            if source_net._input_transform is not None
            else dummy
        )
        normalized_parameter = features[
            :,
            int(spec["coord_dim"]) : int(spec["coord_dim"])
            + int(spec["param_dim"]),
        ]
        with torch.no_grad():
            generated_targets.append(
                source_net.hypernetwork(normalized_parameter)[0].detach().cpu()
            )
    del source_model, source_base, source_net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    curve_rows: list[dict[str, object]] = []
    resources: list[dict[str, object]] = []
    for target_index, (target_values, flat_parameters) in enumerate(
        zip(targets, generated_targets)
    ):
        reset_global_config()
        cfg.random_seed = args.seed
        cfg.set_random_seed(args.seed)
        parameter = np.asarray(target_values, dtype=np.float32)
        base = module.get_model(
            config,
            x_params_fixed=None,
            param_selected_strategy="uniform",
            max_replay_num_params=None,
        )
        target_net = GeneratedTargetPINN(
            int(spec["coord_dim"]),
            int(spec["output_dim"]),
            [
                int(spec["coord_dim"]),
                *(
                    [int(capacity["target_width"])]
                    * int(capacity["target_hidden_layers"])
                ),
                int(spec["output_dim"]),
            ],
            flat_parameters,
        )
        target_net._input_transform = base.net._input_transform
        target_net._output_transform = base.net._output_transform
        model = dde.ParamModel(base.data, target_net)
        configure_model_from_global_config(model)
        model.compile("adam", lr=args.learning_rate)
        zero_shot = metric_row(module, model, parameter, spec)
        curve_rows.append(
            {
                "case": args.case,
                "target_index": target_index,
                "parameter": json.dumps(target_values),
                "step": 0,
                "cumulative_adapt_seconds": 0.0,
                **zero_shot,
            }
        )

        model.data.param_select_strategy = "fixed"
        model.data.parameter_sampler = FixedSampler()
        model.data.x_params_fixed = parameter[None, :]
        model.data.resample_train_points()
        model.compile("adam", lr=args.learning_rate)
        cumulative_seconds = 0.0
        previous_step = 0
        for target_step in args.steps:
            started = time.perf_counter()
            model.train(iterations=target_step - previous_step)
            cumulative_seconds += time.perf_counter() - started
            metrics = metric_row(module, model, parameter, spec)
            curve_rows.append(
                {
                    "case": args.case,
                    "target_index": target_index,
                    "parameter": json.dumps(target_values),
                    "step": target_step,
                    "cumulative_adapt_seconds": cumulative_seconds,
                    **metrics,
                }
            )
            previous_step = target_step
        target_dir = output / f"target_{target_index}"
        target_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(target_dir / "model"))
        resources.append(
            {
                "target_index": target_index,
                "parameter": target_values,
                "trainable_target_parameters": sum(
                    value.numel() for value in model.net.parameters()
                ),
                "total_adapt_seconds": cumulative_seconds,
            }
        )

    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)
    summary = {
        "method": "four-PDE HyperPINN-generated target test-time adaptation",
        "official_hyperpinn_protocol": False,
        "case": args.case,
        "seed": args.seed,
        "source_dir": str(source),
        "source_checkpoint": str(source_checkpoint),
        "target_summary": str(target_summary_path),
        "targets": targets,
        "adaptation": {
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "checkpoints": args.steps,
            "hypernetwork_frozen": True,
            "generated_target_trainable": True,
        },
        "resources": resources,
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
