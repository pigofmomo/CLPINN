from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from metapinn.burgers import BurgersProblem
from metapinn.model import MLP, flatten_parameters, load_flat_parameters
from metapinn.surrogate import WeightSpline
from metapinn.train import (
    TrainSettings,
    clone_state_dict,
    relative_l2,
    seed_everything,
    train_model,
)

EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = EXTERNAL_ROOT / "results" / "new_runs"
PAPER_REFERENCE_ROOT = (
    EXTERNAL_ROOT / "data" / "paper_fidelity" / "metapinn_burgers_256x100"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model-aware Meta-PINN Burgers reproduction")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT / "burgers"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--nu-min", type=float, default=0.005)
    parser.add_argument("--nu-max", type=float, default=0.05)
    parser.add_argument("--support-count", type=int, default=8)
    parser.add_argument(
        "--support-sampling",
        choices=("linspace", "latin_hypercube"),
        default="linspace",
    )
    parser.add_argument(
        "--surrogate-includes-center",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the separately trained center PINN among surrogate supports.",
    )
    parser.add_argument("--test-nus", type=float, nargs="*", default=[0.011, 0.023, 0.041])
    parser.add_argument("--hidden-layers", type=int, default=5)
    parser.add_argument("--width", type=int, default=5)
    parser.add_argument("--n-interior", type=int, default=2048)
    parser.add_argument("--n-boundary", type=int, default=100)
    parser.add_argument("--center-adam-steps", type=int, default=2000)
    parser.add_argument("--center-lbfgs-steps", type=int, default=300)
    parser.add_argument("--support-adam-steps", type=int, default=1000)
    parser.add_argument("--support-lbfgs-steps", type=int, default=200)
    parser.add_argument("--adapt-adam-steps", type=int, default=500)
    parser.add_argument("--adapt-lbfgs-steps", type=int, default=100)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-nx", type=int, default=161)
    parser.add_argument("--eval-nt", type=int, default=81)
    parser.add_argument(
        "--fixed-lhs-points",
        action="store_true",
        help="Use one fixed Latin-hypercube collocation set per task.",
    )
    parser.add_argument(
        "--reference-dir",
        help="Optional stable spectral truth directory; required by --paper-fidelity.",
    )
    parser.add_argument(
        "--load-offline-dir",
        help="Reuse center.pt and support.npz from a completed run in this directory.",
    )
    parser.add_argument(
        "--paper-fidelity",
        action="store_true",
        help="Use the Burgers network, support/test counts and point budget from Penwarden et al.",
    )
    return parser.parse_args()


def apply_smoke(args: argparse.Namespace) -> None:
    args.output_dir = str(DEFAULT_OUTPUT_ROOT / "smoke")
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.support_count = 3
    # Keep the smoke target unseen; using the center would make center and
    # spline initializations identical by construction.
    args.test_nus = [0.023]
    args.n_interior = 128
    args.n_boundary = 32
    args.center_adam_steps = 20
    args.center_lbfgs_steps = 0
    args.support_adam_steps = 10
    args.support_lbfgs_steps = 0
    args.adapt_adam_steps = 10
    args.adapt_lbfgs_steps = 0
    args.eval_every = 5


def apply_paper_fidelity(args: argparse.Namespace) -> None:
    args.nu_min = 0.005
    args.nu_max = 0.05
    args.support_count = 16
    args.support_sampling = "latin_hypercube"
    args.surrogate_includes_center = False
    args.test_nus = np.linspace(args.nu_min, args.nu_max, 32).tolist()
    args.hidden_layers = 5
    args.width = 5
    args.n_interior = 10000
    args.n_boundary = 100
    args.adapt_adam_steps = 500
    args.eval_every = 25
    args.eval_nx = 256
    args.eval_nt = 100
    args.fixed_lhs_points = True
    args.reference_dir = str(PAPER_REFERENCE_ROOT)


def spectral_relative_l2(
    model: torch.nn.Module,
    nu: float,
    device: torch.device,
    reference_dir: Path,
    nx: int = 161,
    nt: int = 81,
) -> float:
    path = reference_dir / f"burgers_nu_{nu:.6f}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"stable Burgers reference is missing: {path}")
    with np.load(path) as data:
        stored_nu = float(data["nu"])
        x_full = np.asarray(data["x"], dtype=np.float64)
        t_full = np.asarray(data["t"], dtype=np.float64)
        solution_full = np.asarray(data["solution"], dtype=np.float64)
    if not np.isclose(stored_nu, nu, rtol=0.0, atol=5e-7):
        raise ValueError(f"reference {path} stores nu={stored_nu}, requested {nu}")
    x_indices = np.linspace(0, x_full.size - 1, nx, dtype=int)
    t_indices = np.linspace(0, t_full.size - 1, nt, dtype=int)
    x = x_full[x_indices]
    t = t_full[t_indices]
    xx, tt = np.meshgrid(x, t, indexing="xy")
    points = np.column_stack((xx.reshape(-1), tt.reshape(-1)))
    reference = solution_full[np.ix_(t_indices, x_indices)].reshape(-1)
    with torch.no_grad():
        prediction = (
            model(torch.as_tensor(points, dtype=torch.float32, device=device))
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
    return float(
        np.linalg.norm(prediction - reference) / np.linalg.norm(reference)
    )


def settings(args: argparse.Namespace, stage: str) -> TrainSettings:
    return TrainSettings(
        adam_steps=getattr(args, f"{stage}_adam_steps"),
        adam_lr=args.adam_lr,
        lbfgs_steps=getattr(args, f"{stage}_lbfgs_steps"),
        n_interior=args.n_interior,
        n_boundary=args.n_boundary,
        eval_every=args.eval_every,
        fixed_lhs_points=args.fixed_lhs_points,
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if args.smoke:
        apply_smoke(args)
    elif args.paper_fidelity:
        apply_paper_fidelity(args)
    if args.support_count < 2:
        raise ValueError("support-count must be at least two")
    if any(not args.nu_min <= nu <= args.nu_max for nu in args.test_nus):
        raise ValueError("test viscosities must lie inside the training interval")

    seed_everything(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"resolved_device": str(device)}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    reference_dir = (
        Path(args.reference_dir).resolve() if args.reference_dir else None
    )

    def evaluate_error(
        model: torch.nn.Module,
        nu: float,
        evaluation_device: torch.device,
        nx: int | None = None,
        nt: int | None = None,
    ) -> float:
        nx = args.eval_nx if nx is None else nx
        nt = args.eval_nt if nt is None else nt
        if reference_dir is None:
            return relative_l2(model, nu, evaluation_device, nx=nx, nt=nt)
        return spectral_relative_l2(
            model,
            nu,
            evaluation_device,
            reference_dir,
            nx=nx,
            nt=nt,
        )

    def new_model() -> MLP:
        return MLP(hidden_layers=args.hidden_layers, width=args.width).to(device)

    center_nu = 0.5 * (args.nu_min + args.nu_max)
    center_model = new_model()
    if args.load_offline_dir:
        offline_dir = Path(args.load_offline_dir).resolve()
        print(f"[1/3] loading center/support PINNs from {offline_dir}", flush=True)
        center_state = torch.load(
            offline_dir / "center.pt", map_location=device, weights_only=True
        )
        center_model.load_state_dict(center_state, strict=True)
        with np.load(offline_dir / "support.npz") as support_data:
            support_nus = np.asarray(support_data["nu"], dtype=np.float64)
            support_matrix = np.asarray(
                support_data["weights"], dtype=np.float64
            )
        center_seconds = 0.0
        support_seconds = 0.0
    else:
        print(
            f"[1/3] training center PINN at nu={center_nu:.7f} on {device}",
            flush=True,
        )
        center_model, _, center_seconds = train_model(
            center_model,
            BurgersProblem(center_nu, device),
            settings(args, "center"),
            args.seed + 10,
        )
        center_state = clone_state_dict(center_model)
        if args.support_sampling == "linspace":
            support_nus = np.linspace(
                args.nu_min, args.nu_max, args.support_count
            )
        else:
            support_rng = np.random.default_rng(args.seed + 50)
            strata = (
                np.arange(args.support_count, dtype=np.float64)
                + support_rng.random(args.support_count)
            ) / args.support_count
            support_rng.shuffle(strata)
            support_nus = np.sort(
                args.nu_min + (args.nu_max - args.nu_min) * strata
            )
        if (
            args.surrogate_includes_center
            and not np.any(np.isclose(support_nus, center_nu))
        ):
            support_nus = np.sort(np.append(support_nus, center_nu))
        support_vectors: list[np.ndarray] = []
        support_seconds = 0.0
        print(
            f"[2/3] training {support_nus.size} aligned support PINNs",
            flush=True,
        )
        for index, nu in enumerate(support_nus):
            if np.isclose(nu, center_nu):
                model = center_model.clone()
            else:
                model = new_model()
                model.load_state_dict(center_state)
                model, _, seconds = train_model(
                    model,
                    BurgersProblem(float(nu), device),
                    settings(args, "support"),
                    args.seed + 100 + index,
                )
                support_seconds += seconds
            support_vectors.append(flatten_parameters(model))
        support_matrix = np.stack(support_vectors)
    torch.save(center_state, output_dir / "center.pt")
    np.savez(output_dir / "support.npz", nu=support_nus, weights=support_matrix)
    spline = WeightSpline(support_nus, support_matrix)

    print(f"[3/3] adapting random, center, and spline initializations", flush=True)
    summary_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for test_index, nu in enumerate(args.test_nus):
        initializers: dict[str, MLP] = {}
        seed_everything(args.seed + 1000 + test_index)
        initializers["random"] = new_model()
        initializers["center"] = new_model()
        initializers["center"].load_state_dict(center_state)
        initializers["spline"] = new_model()
        load_flat_parameters(initializers["spline"], spline(float(nu)))

        for method, model in initializers.items():
            initial_error = evaluate_error(
                model, float(nu), device, nx=81, nt=41
            )
            model, history, elapsed = train_model(
                model,
                BurgersProblem(float(nu), device),
                settings(args, "adapt"),
                args.seed + 2000 + 10 * test_index,
                track_error=True,
                error_function=evaluate_error,
            )
            final_error = evaluate_error(model, float(nu), device)
            final_loss = float(history[-1]["loss"])
            summary_rows.append(
                {
                    "nu": nu,
                    "method": method,
                    "initial_relative_l2": initial_error,
                    "final_relative_l2": final_error,
                    "final_physics_loss": final_loss,
                    "adapt_seconds": elapsed,
                }
            )
            for row in history:
                curve_rows.append({"nu": nu, "method": method, **row})
            torch.save(model.state_dict(), output_dir / f"adapted_{method}_nu_{nu:.6f}.pt")

    write_csv(output_dir / "summary.csv", summary_rows)
    write_csv(output_dir / "curves.csv", curve_rows)
    aggregates: dict[str, dict[str, float]] = {}
    for method in ("random", "center", "spline"):
        selected = [row for row in summary_rows if row["method"] == method]
        aggregates[method] = {
            "mean_initial_relative_l2": float(np.mean([row["initial_relative_l2"] for row in selected])),
            "mean_final_relative_l2": float(np.mean([row["final_relative_l2"] for row in selected])),
            "mean_adapt_seconds": float(np.mean([row["adapt_seconds"] for row in selected])),
        }
    run_summary = {
        "paper": "Penwarden et al., JCP 477 (2023), 111912",
        "center_nu": center_nu,
        "offline_seconds": center_seconds + support_seconds,
        "support_nus": support_nus.tolist(),
        "aggregates": aggregates,
        "artifacts": {name: str(output_dir / name) for name in ("config.json", "center.pt", "support.npz", "summary.csv", "curves.csv")},
    }
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(json.dumps(run_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
