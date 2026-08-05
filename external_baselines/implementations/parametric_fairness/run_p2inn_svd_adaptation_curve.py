#!/usr/bin/env python3
"""Adapt a capacity-matched P2INN with its paper-native SVD mechanism.

The official P2INN phase-2 code freezes the left/right singular-vector bases
and biases of decoder layers 2--6, then updates only their singular values and
the parameter/coordinate modulation layer.  This runner applies the same rule
to the local four-PDE mechanism adaptation while preserving the common target,
training-point and evaluation protocol used by the full-network curve.
"""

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
from torch.nn import functional as F

import cl_pinn as dde
import cl_pinn.config as cfg
from cl_pinn.data.samplers import FixedSampler
from cl_pinn.experiment_config import (
    configure_model_from_global_config,
    reset_global_config,
)

from run_p2inn_four_pde import CASES, GeneralP2INN


class FrozenBasisSVDLinear(nn.Module):
    """Linear layer with fixed SVD bases/bias and trainable singular values."""

    def __init__(self, source: nn.Linear) -> None:
        super().__init__()
        with torch.no_grad():
            left, singular_values, right_t = torch.linalg.svd(
                source.weight.detach(), full_matrices=False
            )
        self.left_basis = nn.Parameter(left, requires_grad=False)
        self.singular_values = nn.Parameter(singular_values)
        self.right_basis_t = nn.Parameter(right_t, requires_grad=False)
        self.bias = nn.Parameter(source.bias.detach().clone(), requires_grad=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = (self.left_basis * self.singular_values.unsqueeze(0)) @ self.right_basis_t
        return F.linear(inputs, weight, self.bias)


def convert_to_paper_svd(source: GeneralP2INN) -> GeneralP2INN:
    """Convert decoder blocks 2--6 and reproduce the official trainable set."""

    source.blocks = nn.ModuleList(
        [FrozenBasisSVDLinear(layer) for layer in source.blocks]
    )
    apply_paper_trainable_rule(source)
    return source


def apply_paper_trainable_rule(source: nn.Module) -> None:
    """Reapply freezing after DeepXDE compile re-enables all parameters."""

    for parameter in source.parameters():
        parameter.requires_grad = False
    for block in source.blocks:
        block.singular_values.requires_grad = True
    for parameter in source.modulation.parameters():
        parameter.requires_grad = True


def configure_svd_optimizer(model, learning_rate: float) -> None:
    """Restrict optimizer state to the paper-native subset.

    DeepXDE temporarily re-enables all network gradients during internal metric
    evaluation.  Restricting the optimizer parameter group is therefore the
    durable guarantee that frozen phase-1 weights cannot be updated.
    """

    apply_paper_trainable_rule(model.net)
    selected = [
        parameter for parameter in model.net.parameters() if parameter.requires_grad
    ]
    model.opt = torch.optim.Adam(selected, lr=learning_rate)
    model.lr_scheduler = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--target-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--steps", type=int, nargs="+", default=[25, 50, 100, 250, 500]
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def checkpoint(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("run_0_seed_*/model-*.pt"))
    if not candidates:
        raise FileNotFoundError(f"missing P2INN checkpoint under {run_dir}")
    return candidates[-1]


def load_model_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"unsupported checkpoint payload: {path}")
    return payload["model_state_dict"]


def metric_row(module, model, parameter: np.ndarray, spec: dict) -> dict[str, float]:
    evaluated = module.evaluate_param(
        model,
        parameter,
        ["mse", "l2 relative error", "max absolute error"],
    )[0]
    parameter_dim = len(spec["parameter_columns"])
    return {
        name: float(value)
        for name, value in zip(spec["metric_columns"], evaluated[parameter_dim:])
    }


def trainable_parameter_breakdown(net: nn.Module) -> dict[str, int]:
    singular_values = sum(
        parameter.numel()
        for name, parameter in net.named_parameters()
        if name.endswith("singular_values") and parameter.requires_grad
    )
    modulation = sum(
        parameter.numel()
        for name, parameter in net.named_parameters()
        if name.startswith("modulation.") and parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in net.parameters() if parameter.requires_grad)
    return {
        "singular_values": singular_values,
        "modulation": modulation,
        "total": total,
    }


def main() -> int:
    args = parse_args()
    if sorted(set(args.steps)) != args.steps or args.steps[0] <= 0:
        raise ValueError("--steps must be unique, positive and increasing")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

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
    spec = CASES[args.case]
    module = importlib.import_module(str(spec["module"]))
    source_checkpoint = checkpoint(source)
    source_state = load_model_state(source_checkpoint)
    capacity = source_summary["capacity_match"]
    config = dict(source_summary["config"])
    device = torch.device(args.device)
    curve_rows: list[dict[str, object]] = []
    resources: list[dict[str, object]] = []
    equivalence_errors: list[float] = []

    for target_index, target_values in enumerate(targets):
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
        phase1 = GeneralP2INN(
            int(spec["coord_dim"]),
            int(spec["param_dim"]),
            int(spec["output_dim"]),
            int(capacity["latent_width"]),
            int(capacity["encoder_width"]),
        )
        phase1.load_state_dict(source_state, strict=True)
        phase1._input_transform = base.net._input_transform
        phase1._output_transform = base.net._output_transform
        phase1.to(device)

        # Verify that SVD materialization preserves the phase-1 function before
        # any online optimization.  The seed is fixed and these samples are not
        # used for model selection or reporting.
        probe = torch.rand(
            64,
            int(spec["coord_dim"]) + int(spec["param_dim"]),
            device=device,
        )
        with torch.no_grad():
            phase1_probe = phase1(probe)
        net = convert_to_paper_svd(phase1)
        with torch.no_grad():
            svd_probe = net(probe)
        equivalence_errors.append(
            float(torch.max(torch.abs(phase1_probe - svd_probe)).item())
        )

        model = dde.ParamModel(base.data, net)
        configure_model_from_global_config(model)
        model.compile("adam", lr=args.learning_rate)
        configure_svd_optimizer(model, args.learning_rate)
        frozen_snapshot = {
            name: value.detach().clone()
            for name, value in model.net.named_parameters()
            if not value.requires_grad
        }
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
        cumulative_seconds = 0.0
        previous_step = 0
        for target_step in args.steps:
            started = time.perf_counter()
            model.train(iterations=target_step - previous_step)
            cumulative_seconds += time.perf_counter() - started
            apply_paper_trainable_rule(model.net)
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
        frozen_max_abs_change = max(
            float(
                torch.max(
                    torch.abs(
                        dict(model.net.named_parameters())[name].detach() - initial
                    )
                ).item()
            )
            for name, initial in frozen_snapshot.items()
        )
        resources.append(
            {
                "target_index": target_index,
                "parameter": target_values,
                "trainable_parameters": trainable_parameter_breakdown(model.net),
                "total_parameters": sum(
                    value.numel() for value in model.net.parameters()
                ),
                "optimizer_parameter_count": sum(
                    value.numel()
                    for group in model.opt.param_groups
                    for value in group["params"]
                ),
                "frozen_max_abs_change": frozen_max_abs_change,
                "total_adapt_seconds": cumulative_seconds,
            }
        )

    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)

    summary = {
        "method": "capacity-matched P2INN paper-native SVD test-time adaptation",
        "official_four_case_reproduction": False,
        "paper_native_online_rule": True,
        "case": args.case,
        "seed": args.seed,
        "device": args.device,
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "source_dir": str(source),
        "source_checkpoint": str(source_checkpoint),
        "target_summary": str(target_summary_path),
        "targets": targets,
        "adaptation": {
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "checkpoints": args.steps,
            "trainable_rule": (
                "decoder blocks 2--6 singular values plus modulation weight/bias; "
                "all SVD bases, decoder biases and remaining layers frozen"
            ),
            "official_source": (
                "official_sources/P2INN_ICML2024/model.py:"
                "P2INN_phase2_svd and train_svd_mod.py"
            ),
        },
        "phase1_svd_max_abs_equivalence_error": max(equivalence_errors),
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
