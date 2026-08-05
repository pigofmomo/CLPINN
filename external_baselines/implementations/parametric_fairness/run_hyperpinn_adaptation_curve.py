#!/usr/bin/env python3
"""Adapt HyperPINN-generated Burgers target networks on fixed test tasks.

This is a common-protocol diagnostic rather than an official HyperPINN/DATS
test-time adaptation procedure.  The trained hypernetwork is frozen; for each
test parameter its generated coordinate-PINN weights initialize an independent
single-task PINN, and only those generated target weights are optimized.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[3]
META_ROOT = PROJECT_ROOT / "external_baselines" / "implementations" / "metapinn_reproduction"
sys.path.insert(0, str(META_ROOT))

from metapinn.burgers import BurgersProblem  # noqa: E402
from metapinn.p2inn import HyperPINN  # noqa: E402
from metapinn.train import seed_everything  # noqa: E402


class GeneratedTargetPINN(nn.Module):
    """Ordinary coordinate PINN initialized from HyperPINN's flat output."""

    def __init__(self, sizes: list[int], flat_parameters: torch.Tensor):
        super().__init__()
        if flat_parameters.ndim != 1:
            raise ValueError("flat_parameters must be one-dimensional")
        self.layers = nn.ModuleList(
            nn.Linear(in_features, out_features)
            for in_features, out_features in zip(sizes[:-1], sizes[1:])
        )
        offset = 0
        with torch.no_grad():
            for layer in self.layers:
                weight_count = layer.in_features * layer.out_features
                layer.weight.copy_(
                    flat_parameters[offset : offset + weight_count].reshape(
                        layer.out_features, layer.in_features
                    )
                )
                offset += weight_count
                layer.bias.copy_(
                    flat_parameters[offset : offset + layer.out_features]
                )
                offset += layer.out_features
        if offset != flat_parameters.numel():
            raise ValueError("flat parameter count does not match target architecture")

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        hidden = coordinates
        for layer in self.layers[:-1]:
            hidden = torch.tanh(layer(hidden))
        return self.layers[-1](hidden)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--steps", type=int, nargs="+", default=[25, 50, 100, 250, 500])
    parser.add_argument(
        "--p-values", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6, 0.9]
    )
    return parser.parse_args()


def evaluate(
    model: nn.Module,
    parameter: float,
    device: torch.device,
    reference_dir: Path,
) -> dict[str, float]:
    reference = np.load(
        reference_dir / f"Burgers_nu_{parameter:.2e}.npy"
    ).reshape(-1)
    x = np.linspace(-1.0, 1.0, 200)
    t = np.linspace(0.0, 1.0, 100)
    xx, tt = np.meshgrid(x, t)
    points = np.column_stack((xx.reshape(-1), tt.reshape(-1)))
    with torch.no_grad():
        prediction = (
            model(torch.as_tensor(points, dtype=torch.float32, device=device))
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
    difference = prediction - reference
    return {
        "mse": float(np.mean(difference**2)),
        "relative_l2": float(
            np.linalg.norm(difference) / np.linalg.norm(reference)
        ),
        "max_absolute_error": float(np.max(np.abs(difference))),
    }


def main() -> int:
    args = arguments()
    if sorted(set(args.steps)) != args.steps or not args.steps or args.steps[0] <= 0:
        raise SystemExit("--steps must be unique, positive and increasing")
    if not args.p_values or any(not 0.01 <= value <= 1.0 for value in args.p_values):
        raise SystemExit("--p-values must lie in [0.01, 1.0]")

    source = Path(args.source_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    source_summary = json.loads(
        (source / "run_summary.json").read_text(encoding="utf-8")
    )
    config = source_summary["config"]
    if source_summary.get("aggregates", {}).keys() != {"hyperpinn"}:
        raise ValueError("source run must contain only the hyperpinn method")
    device = torch.device(config["device"])
    reference_dir = Path(config["reference_dir"]).resolve()
    hyper = HyperPINN(
        target_width=int(config["hyper_target_width"]),
        target_hidden_layers=int(config["hyper_target_hidden_layers"]),
        hyper_width=int(config["hyper_width"]),
        hyper_hidden_layers=int(config["hyper_hidden_layers"]),
    ).to(device)
    checkpoint = source / "hyperpinn.pt"
    hyper.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    hyper.eval()
    for value in hyper.parameters():
        value.requires_grad_(False)

    rows: list[dict[str, float | int]] = []
    resources: list[dict[str, float | int]] = []
    for target_index, parameter in enumerate(args.p_values):
        seed_everything(args.seed)
        normalized = 2.0 * (
            (float(parameter) - float(config["p_min"]))
            / (float(config["p_max"]) - float(config["p_min"]))
        ) - 1.0
        with torch.no_grad():
            flat = hyper.hypernetwork(
                torch.tensor([[normalized]], dtype=torch.float32, device=device)
            )[0]
        target = GeneratedTargetPINN(list(hyper.target_sizes), flat).to(device)
        zero = evaluate(target, parameter, device, reference_dir)
        rows.append(
            {
                "target_index": target_index,
                "p": parameter,
                "step": 0,
                "cumulative_adapt_seconds": 0.0,
                **zero,
            }
        )

        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.seed + target_index)
        problem = BurgersProblem(float(parameter) / math.pi, device)
        batch = problem.sample(
            int(config["n_interior"]),
            int(config["n_boundary"]),
            generator,
        )
        optimizer = torch.optim.Adam(target.parameters(), lr=args.learning_rate)
        cumulative = 0.0
        previous = 0
        for target_step in args.steps:
            started = time.perf_counter()
            for _ in range(target_step - previous):
                loss = sum(problem.losses(target, batch).values())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            cumulative += time.perf_counter() - started
            metrics = evaluate(target, parameter, device, reference_dir)
            rows.append(
                {
                    "target_index": target_index,
                    "p": parameter,
                    "step": target_step,
                    "cumulative_adapt_seconds": cumulative,
                    **metrics,
                }
            )
            previous = target_step
        torch.save(target.state_dict(), output / f"target_{target_index}.pt")
        resources.append(
            {
                "target_index": target_index,
                "p": parameter,
                "trainable_target_parameters": sum(
                    value.numel() for value in target.parameters()
                ),
                "total_adapt_seconds": cumulative,
            }
        )

    with (output / "curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "method": "HyperPINN-generated target test-time adaptation",
        "official_hyperpinn_or_dats_protocol": False,
        "seed": args.seed,
        "source_dir": str(source),
        "source_checkpoint": str(checkpoint),
        "p_values": args.p_values,
        "adaptation": {
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "checkpoints": args.steps,
            "hypernetwork_frozen": True,
            "generated_target_trainable": True,
            "fixed_collocation_batch": True,
        },
        "offline_hypernetwork_parameters": sum(
            value.numel() for value in hyper.parameters()
        ),
        "resources": resources,
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
