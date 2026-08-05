from __future__ import annotations

"""Stable spectral reference generator for the HyperPINN Burgers interval."""

import argparse
import json
from pathlib import Path

import numpy as np


EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    EXTERNAL_ROOT / "data" / "paper_fidelity" / "hyperpinn_burgers"
)


def _etdrk4_coefficients(
    linear: np.ndarray, time_step: float, contour_points: int = 32
) -> tuple[np.ndarray, ...]:
    roots = np.exp(
        1j
        * np.pi
        * (np.arange(1, contour_points + 1, dtype=np.float64) - 0.5)
        / contour_points
    )
    lr = time_step * linear[:, None] + roots[None, :]
    exponential = np.exp(time_step * linear)
    exponential_half = np.exp(0.5 * time_step * linear)
    q = time_step * np.real(np.mean((np.exp(0.5 * lr) - 1.0) / lr, axis=1))
    f1 = time_step * np.real(
        np.mean(
            (-4.0 - lr + np.exp(lr) * (4.0 - 3.0 * lr + lr**2))
            / lr**3,
            axis=1,
        )
    )
    f2 = time_step * np.real(
        np.mean(
            (2.0 + lr + np.exp(lr) * (-2.0 + lr)) / lr**3,
            axis=1,
        )
    )
    f3 = time_step * np.real(
        np.mean(
            (-4.0 - 3.0 * lr - lr**2 + np.exp(lr) * (4.0 - lr))
            / lr**3,
            axis=1,
        )
    )
    return exponential, exponential_half, q, f1, f2, f3


def solve_burgers_spectral(
    nu: float,
    x_evaluation: np.ndarray,
    t_evaluation: np.ndarray,
    n_space: int = 512,
    max_time_step: float = 2.5e-4,
) -> np.ndarray:
    """Solve periodic/odd Burgers, equivalent to the zero-Dirichlet task."""

    if not 0 < nu:
        raise ValueError("viscosity must be positive")
    x_evaluation = np.asarray(x_evaluation, dtype=np.float64)
    t_evaluation = np.asarray(t_evaluation, dtype=np.float64)
    if t_evaluation.ndim != 1 or not np.all(np.diff(t_evaluation) > 0):
        raise ValueError("evaluation times must be a strictly increasing vector")
    if not np.isclose(t_evaluation[0], 0.0):
        raise ValueError("evaluation times must start at zero")
    time_intervals = np.diff(t_evaluation)
    if not np.allclose(time_intervals, time_intervals[0]):
        raise ValueError("reference generator currently expects a uniform time grid")
    steps_per_output = int(np.ceil(time_intervals[0] / max_time_step))
    time_step = float(time_intervals[0] / steps_per_output)

    x_periodic = np.linspace(-1.0, 1.0, n_space, endpoint=False)
    spacing = 2.0 / n_space
    wave_numbers = 2.0 * np.pi * np.fft.fftfreq(n_space, d=spacing)
    modes = np.fft.fftfreq(n_space) * n_space
    dealias = np.abs(modes) <= n_space / 3
    linear = -nu * wave_numbers**2
    exponential, exponential_half, q, f1, f2, f3 = _etdrk4_coefficients(
        linear, time_step
    )

    def nonlinear(fourier_state: np.ndarray) -> np.ndarray:
        physical = np.fft.ifft(fourier_state).real
        result = -0.5j * wave_numbers * np.fft.fft(physical**2)
        result[~dealias] = 0.0
        return result

    fourier_state = np.fft.fft(-np.sin(np.pi * x_periodic))
    solution = np.empty((t_evaluation.size, x_evaluation.size), dtype=np.float64)

    def interpolate(state: np.ndarray) -> np.ndarray:
        physical = np.fft.ifft(state).real
        return np.interp(
            x_evaluation,
            np.append(x_periodic, 1.0),
            np.append(physical, physical[0]),
        )

    solution[0] = interpolate(fourier_state)
    for output_index in range(1, t_evaluation.size):
        for _ in range(steps_per_output):
            n_current = nonlinear(fourier_state)
            a = exponential_half * fourier_state + q * n_current
            n_a = nonlinear(a)
            b = exponential_half * fourier_state + q * n_a
            n_b = nonlinear(b)
            c = exponential_half * a + q * (2.0 * n_b - n_current)
            n_c = nonlinear(c)
            fourier_state = (
                exponential * fourier_state
                + f1 * n_current
                + 2.0 * f2 * (n_a + n_b)
                + f3 * n_c
            )
        solution[output_index] = interpolate(fourier_state)
    return solution


def reference_path(output: Path, nu: float) -> Path:
    return output / f"burgers_nu_{nu:.6f}.npz"


def generate_reference(
    output: Path,
    nu: float,
    nx: int,
    nt: int,
    n_space: int,
    max_time_step: float,
) -> Path:
    x = np.linspace(-1.0, 1.0, nx)
    t = np.linspace(0.0, 1.0, nt)
    solution = solve_burgers_spectral(
        nu, x, t, n_space=n_space, max_time_step=max_time_step
    )
    path = reference_path(output, nu)
    np.savez_compressed(
        path,
        nu=np.asarray(nu),
        x=x,
        t=t,
        solution=solution,
        n_space=np.asarray(n_space),
        max_time_step=np.asarray(max_time_step),
    )
    return path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--nus", type=float, nargs="+", required=True)
    parser.add_argument("--nx", type=int, default=161)
    parser.add_argument("--nt", type=int, default=81)
    parser.add_argument("--n-space", type=int, default=512)
    parser.add_argument("--max-time-step", type=float, default=2.5e-4)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = [
        generate_reference(
            output,
            nu,
            args.nx,
            args.nt,
            args.n_space,
            args.max_time_step,
        )
        for nu in args.nus
    ]
    manifest = {
        "equation": "u_t + u*u_x - nu*u_xx = 0",
        "domain": {"x": [-1.0, 1.0], "t": [0.0, 1.0]},
        "initial_condition": "-sin(pi*x)",
        "boundary_condition": "u(-1,t)=u(1,t)=0; odd periodic spectral solve",
        "solver": "Fourier pseudospectral ETDRK4 with 2/3 dealiasing",
        "nx": args.nx,
        "nt": args.nt,
        "n_space": args.n_space,
        "max_time_step": args.max_time_step,
        "files": [str(path.name) for path in paths],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), **manifest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
