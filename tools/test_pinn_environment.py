#!/usr/bin/env python3
"""Validate the active CL-PINN Python environment and numerical device."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import random
import sys
from pathlib import Path

import bayes_opt
import numpy as np
import scipy
import sklearn
import skopt
import torch


ROOT = Path(__file__).resolve().parents[1]
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    if not condition:
        FAILURES.append(f"{name}: {detail}")


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "<not installed>"


def seeded_result(seed: int, device: torch.device) -> torch.Tensor:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    x = torch.randn(128, 128, device=device)
    w = torch.randn(128, 64, device=device)
    return torch.tanh(x @ w)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="在无 CUDA 时允许只检查 CPU；正式 GPU 服务器验收不应使用此选项。",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="可见 CUDA 设备中的索引，默认 0。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("DDE_BACKEND", "pytorch")
    sys.path.insert(0, str(ROOT))

    import cl_pinn
    import deepxde
    from cl_pinn import runner

    print("=== CL-PINN environment validation ===")
    print(f"project={ROOT}")
    print(f"python={sys.version.split()[0]}")
    print(f"torch={torch.__version__}, cuda_runtime={torch.version.cuda}")
    for distribution in (
        "numpy",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "bayesian-optimization",
        "scikit-optimize",
    ):
        print(f"{distribution}={package_version(distribution)}")

    check(
        "Python >= 3.10",
        sys.version_info >= (3, 10),
        sys.version.split()[0],
    )
    check("NumPy import", bool(np.__version__), np.__version__)
    check("SciPy import", bool(scipy.__version__), scipy.__version__)
    check("scikit-learn import", bool(sklearn.__version__), sklearn.__version__)
    check("scikit-optimize import", bool(skopt.__version__), skopt.__version__)
    check("bayes_opt import", hasattr(bayes_opt, "BayesianOptimization"), "imported")
    check(
        "DDE backend",
        os.environ.get("DDE_BACKEND") == "pytorch",
        os.environ.get("DDE_BACKEND", "<unset>"),
    )
    check("cl_pinn import", cl_pinn.__file__ is not None, str(cl_pinn.__file__))
    check("deepxde import", deepxde.__file__ is not None, str(deepxde.__file__))
    check("runner entry point", callable(runner.main), str(runner.main))

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        check("Visible GPU setting", visible_devices != "", visible_devices)
    else:
        print(f"[INFO] Visible GPU setting: {visible_devices or '<empty>'}")
    check(
        "CUDA available",
        cuda_available or args.allow_cpu,
        f"{cuda_available} (allow_cpu={args.allow_cpu})",
    )
    gpu_count = torch.cuda.device_count()
    if cuda_available:
        check("Visible GPU count", gpu_count >= 1, str(gpu_count))
        check(
            "Device index",
            0 <= args.device_index < gpu_count,
            f"requested={args.device_index}, count={gpu_count}",
        )
        if not 0 <= args.device_index < gpu_count:
            print("\nVALIDATION FAILED")
            return 1
        gpu_names = [torch.cuda.get_device_name(index) for index in range(gpu_count)]
        print(f"visible_gpus={gpu_names}")
        device = torch.device(f"cuda:{args.device_index}")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        device = torch.device("cpu")
        print("visible_gpus=[]; CPU-only validation requested")

    # Basic compute on the selected device.
    a = torch.randn(512, 512, device=device)
    b = a @ a.T
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    check("Matrix multiplication", torch.isfinite(b).all().item(), str(b.device))

    # Second derivative, representative of PINN residual calculations.
    x = torch.linspace(-1.0, 1.0, 2048, device=device, requires_grad=True)
    y = torch.sin(x) ** 2
    dy = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    d2y = torch.autograd.grad(dy.sum(), x)[0]
    check(
        "Second-order autograd",
        torch.isfinite(d2y).all().item(),
        f"{d2y.numel()} finite values on {d2y.device}",
    )

    # Same seed and operation should reproduce exactly within the active environment.
    first = seeded_result(2026, device)
    second = seeded_result(2026, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    check(
        "Seed repeatability",
        torch.equal(first, second),
        f"max_abs_diff={torch.max(torch.abs(first - second)).item():.3e}",
    )

    if FAILURES:
        print("\nVALIDATION FAILED:")
        for failure in FAILURES:
            print(f"- {failure}")
        return 1
    print("=== ALL TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
