from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
import torch

from .burgers import BurgersProblem, cole_hopf_reference


@dataclass
class TrainSettings:
    adam_steps: int
    adam_lr: float
    lbfgs_steps: int
    n_interior: int
    n_boundary: int
    eval_every: int = 25
    fixed_lhs_points: bool = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@lru_cache(maxsize=64)
def _evaluation_data(nu: float, nx: int, nt: int) -> tuple[np.ndarray, np.ndarray]:
    x_values = np.linspace(-1.0, 1.0, nx)
    t_values = np.linspace(0.0, 1.0, nt)
    xx, tt = np.meshgrid(x_values, t_values, indexing="xy")
    points = np.column_stack((xx.reshape(-1), tt.reshape(-1)))
    reference = cole_hopf_reference(nu, points[:, 0], points[:, 1])
    return points, reference


def relative_l2(
    model: torch.nn.Module,
    nu: float,
    device: torch.device,
    nx: int = 161,
    nt: int = 81,
) -> float:
    points, reference = _evaluation_data(float(nu), nx, nt)
    with torch.no_grad():
        prediction = (
            model(torch.as_tensor(points, dtype=torch.float32, device=device))
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
    return float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def train_model(
    model: torch.nn.Module,
    problem: BurgersProblem,
    settings: TrainSettings,
    seed: int,
    track_error: bool = False,
    error_function: Callable[
        [torch.nn.Module, float, torch.device], float
    ] | None = None,
) -> tuple[torch.nn.Module, list[dict[str, float]], float]:
    """Train with Adam then optional full-batch L-BFGS."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    history: list[dict[str, float]] = []
    start_time = time.perf_counter()
    fixed_batch = (
        problem.sample_fixed_lhs(
            settings.n_interior, settings.n_boundary, seed
        )
        if settings.fixed_lhs_points
        else None
    )

    def next_batch() -> object:
        if fixed_batch is None:
            return problem.sample(
                settings.n_interior, settings.n_boundary, generator
            )
        return type(fixed_batch)(
            interior=fixed_batch.interior.detach().clone().requires_grad_(True),
            initial_x=fixed_batch.initial_x,
            boundary=fixed_batch.boundary,
        )

    def record(
        step: int,
        optimizer_name: str,
        batch_loss: float,
        optimizer_iterations: int | None = None,
        function_evaluations: int | None = None,
    ) -> None:
        row = {
            "step": float(step),
            "loss": float(batch_loss),
            "elapsed_seconds": float(time.perf_counter() - start_time),
            "optimizer": optimizer_name,
        }
        if optimizer_iterations is not None:
            row["optimizer_iterations"] = float(optimizer_iterations)
        if function_evaluations is not None:
            row["function_evaluations"] = float(function_evaluations)
        if track_error:
            evaluator = error_function or relative_l2
            row["relative_l2"] = evaluator(model, problem.nu, problem.device)
        history.append(row)

    optimizer = torch.optim.Adam(model.parameters(), lr=settings.adam_lr)
    for step in range(settings.adam_steps):
        batch = next_batch()
        optimizer.zero_grad(set_to_none=True)
        loss = problem.loss(model, batch)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % settings.eval_every == 0 or step + 1 == settings.adam_steps:
            record(step + 1, "adam", float(loss.detach().cpu()))

    if settings.lbfgs_steps > 0:
        batch = next_batch()
        optimizer_lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=0.1,
            max_iter=settings.lbfgs_steps,
            tolerance_grad=1e-6,
            tolerance_change=1e-9,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer_lbfgs.zero_grad(set_to_none=True)
            batch.interior.grad = None
            closure_loss = problem.loss(model, batch)
            closure_loss.backward()
            return closure_loss

        optimizer_lbfgs.step(closure)
        # ``LBFGS.step`` returns the loss from its first closure evaluation,
        # not the loss at the accepted final parameters. Re-evaluate so the
        # exported "final_physics_loss" is genuinely post-L-BFGS.
        final_loss = problem.loss(model, batch)
        first_parameter = next(iter(model.parameters()))
        lbfgs_state = optimizer_lbfgs.state[first_parameter]
        record(
            settings.adam_steps + settings.lbfgs_steps,
            "lbfgs",
            float(final_loss.detach().cpu()),
            optimizer_iterations=int(lbfgs_state.get("n_iter", 0)),
            function_evaluations=int(lbfgs_state.get("func_evals", 0)),
        )

    return model, history, time.perf_counter() - start_time


def clone_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def load_state_dict_copy(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    model.load_state_dict(copy.deepcopy(state))
