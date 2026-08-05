from __future__ import annotations

"""Benchmark the paper-shaped HyperPINN target against small/large PINNs."""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from run_hyperpinn_paper_burgers import PaperHyperPINN, make_model  # noqa: E402
from metapinn.model import MLP  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hyper-dir", required=True)
    parser.add_argument("--controls-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--inner", type=int, default=1000)
    return parser.parse_args()


@torch.no_grad()
def benchmark(
    operation: Callable[[], torch.Tensor],
    device: torch.device,
    warmup: int,
    repeats: int,
    inner: int,
) -> dict[str, float]:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize(device)
    samples: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            operation()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end) * 1000.0 / inner))
    return {
        "median_microseconds": float(statistics.median(samples)),
        "mean_microseconds": float(statistics.mean(samples)),
        "min_microseconds": float(min(samples)),
        "max_microseconds": float(max(samples)),
    }


def main() -> int:
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for a V100-comparable latency check")
    device = torch.device(args.device)
    hyper_dir = Path(args.hyper_dir).resolve()
    controls_dir = Path(args.controls_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    hyper = PaperHyperPINN().to(device)
    hyper.load_state_dict(
        torch.load(
            hyper_dir / "hyperpinn.pt", map_location=device, weights_only=True
        ),
        strict=True,
    )
    small = make_model("small_pinn", "generated_target").to(device)
    small.load_state_dict(
        torch.load(
            controls_dir / "small_pinn.pt",
            map_location=device,
            weights_only=True,
        ),
        strict=True,
    )
    large = make_model("large_pinn", "generated_target").to(device)
    large.load_state_dict(
        torch.load(
            controls_dir / "large_pinn.pt",
            map_location=device,
            weights_only=True,
        ),
        strict=True,
    )
    for model in (hyper, small, large):
        model.eval()

    normalized_nu = torch.tensor([[0.0]], dtype=torch.float32, device=device)
    point = torch.tensor([[0.1, 0.5]], dtype=torch.float32, device=device)
    batch = torch.rand((1000, 2), dtype=torch.float32, device=device)
    parameter_single = normalized_nu.expand(1, 1)
    parameter_batch = normalized_nu.expand(batch.shape[0], 1)
    with torch.no_grad():
        cached_parameters = hyper.hypernetwork(normalized_nu)
    materialized_target = MLP(hidden_layers=6, width=8).to(device)
    offset = 0
    with torch.no_grad():
        for parameter in materialized_target.parameters():
            count = parameter.numel()
            parameter.copy_(
                cached_parameters[0, offset : offset + count].reshape_as(
                    parameter
                )
            )
            offset += count
    if offset != hyper.target_parameter_count:
        raise RuntimeError("failed to materialize every generated target parameter")
    materialized_target.eval()
    with torch.no_grad():
        materialization_max_abs_difference = float(
            torch.max(
                torch.abs(
                    hyper._apply_target(batch, cached_parameters)
                    - materialized_target(batch)
                )
            ).cpu()
        )
    if materialization_max_abs_difference > 1e-6:
        raise RuntimeError("materialized target does not match functional target")

    single_inner = args.inner
    batch_inner = max(20, args.inner // 20)
    measurements = {
        "hypernetwork_generate_once": benchmark(
            lambda: hyper.hypernetwork(normalized_nu),
            device,
            args.warmup,
            args.repeats,
            single_inner,
        ),
        "hyper_target_cached_single": benchmark(
            lambda: hyper._apply_target(point, cached_parameters),
            device,
            args.warmup,
            args.repeats,
            single_inner,
        ),
        "hyper_target_materialized_single": benchmark(
            lambda: materialized_target(point),
            device,
            args.warmup,
            args.repeats,
            single_inner,
        ),
        "hyper_full_single": benchmark(
            lambda: hyper.forward_fixed_parameter(point, normalized_nu),
            device,
            args.warmup,
            args.repeats,
            single_inner,
        ),
        "small_pinn_single": benchmark(
            lambda: small(point, parameter_single),
            device,
            args.warmup,
            args.repeats,
            single_inner,
        ),
        "large_pinn_single": benchmark(
            lambda: large(point, parameter_single),
            device,
            args.warmup,
            args.repeats,
            single_inner,
        ),
        "hyper_target_cached_batch1000": benchmark(
            lambda: hyper._apply_target(batch, cached_parameters),
            device,
            min(args.warmup, 100),
            args.repeats,
            batch_inner,
        ),
        "hyper_target_materialized_batch1000": benchmark(
            lambda: materialized_target(batch),
            device,
            min(args.warmup, 100),
            args.repeats,
            batch_inner,
        ),
        "large_pinn_batch1000": benchmark(
            lambda: large(batch, parameter_batch),
            device,
            min(args.warmup, 100),
            args.repeats,
            batch_inner,
        ),
    }
    result = {
        "status": "independent V100 latency reproduction",
        "device": torch.cuda.get_device_name(device),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "single_inner": single_inner,
        "batch_inner": batch_inner,
        "parameters": {
            "hypernetwork": sum(p.numel() for p in hyper.parameters()),
            "hyper_target": hyper.target_parameter_count,
            "small_pinn": sum(p.numel() for p in small.parameters()),
            "large_pinn": sum(p.numel() for p in large.parameters()),
        },
        "materialization_max_abs_difference": (
            materialization_max_abs_difference
        ),
        "measurements": measurements,
        "paper_single_point_microseconds": {
            "hyper_target": 86.0,
            "small_pinn": 92.0,
            "large_pinn": 158.0,
            "hypernetwork": 158.0,
        },
        "notes": [
            "Materialized Hyper target latency excludes the once-per-parameter hypernetwork call.",
            "The functional cached path is retained only to expose local slicing overhead.",
            "Absolute latency depends on software versions; model ordering is the primary check.",
        ],
    }
    (output_dir / "latency.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
