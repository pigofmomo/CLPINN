from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from .burgers import BurgersProblem
from .model import MLP


@dataclass
class ReptileSettings:
    meta_iterations: int = 200
    tasks_per_meta_batch: int = 4
    inner_steps: int = 5
    inner_lr: float = 1e-3
    meta_step_size: float = 0.2
    n_interior: int = 512
    n_boundary: int = 64


def reptile_train(
    model: MLP,
    nu_min: float,
    nu_max: float,
    settings: ReptileSettings,
    device: torch.device,
    seed: int,
) -> tuple[MLP, list[dict[str, float]]]:
    """First-order Reptile over Burgers viscosity tasks.

    Each task clone takes ``inner_steps`` Adam updates. The outer update moves
    the shared initialization toward the mean adapted parameter vector.
    """

    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []
    for iteration in range(settings.meta_iterations):
        task_nus = rng.uniform(nu_min, nu_max, settings.tasks_per_meta_batch)
        adapted_parameters: list[list[torch.Tensor]] = []
        task_losses: list[float] = []
        for task_index, nu in enumerate(task_nus):
            task_model = copy.deepcopy(model)
            optimizer = torch.optim.Adam(task_model.parameters(), lr=settings.inner_lr)
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed + 100000 * iteration + task_index)
            problem = BurgersProblem(float(nu), device)
            loss = torch.tensor(float("nan"), device=device)
            for _ in range(settings.inner_steps):
                batch = problem.sample(settings.n_interior, settings.n_boundary, generator)
                optimizer.zero_grad(set_to_none=True)
                loss = problem.loss(task_model, batch)
                loss.backward()
                optimizer.step()
            adapted_parameters.append(
                [parameter.detach().clone() for parameter in task_model.parameters()]
            )
            task_losses.append(float(loss.detach().cpu()))

        fraction = iteration / max(1, settings.meta_iterations - 1)
        epsilon = settings.meta_step_size * (1.0 - 0.9 * fraction)
        with torch.no_grad():
            for parameter_index, parameter in enumerate(model.parameters()):
                target = torch.stack(
                    [task[parameter_index] for task in adapted_parameters], dim=0
                ).mean(dim=0)
                parameter.add_(epsilon * (target - parameter))
        if iteration == 0 or (iteration + 1) % 10 == 0 or iteration + 1 == settings.meta_iterations:
            history.append(
                {
                    "meta_iteration": float(iteration + 1),
                    "mean_inner_loss": float(np.mean(task_losses)),
                    "meta_step_size": float(epsilon),
                }
            )
    return model, history

