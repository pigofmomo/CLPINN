from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .burgers import BurgersProblem
from .model import MLP
from .train import TrainSettings, train_model


class GPTBasisModel(nn.Module):
    """Linear meta-network whose frozen activations are pretrained PINNs."""

    def __init__(self, bases: list[MLP]):
        super().__init__()
        if not bases:
            raise ValueError("at least one basis PINN is required")
        self.bases = nn.ModuleList([copy.deepcopy(model) for model in bases])
        for basis in self.bases:
            basis.requires_grad_(False)
        self.coefficients = nn.Parameter(torch.full((len(bases),), 1.0 / len(bases)))

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        values = torch.cat([basis(xt) for basis in self.bases], dim=1)
        return values @ self.coefficients[:, None]


@dataclass
class CoefficientSettings:
    steps: int = 200
    lr: float = 2e-2
    n_interior: int = 1024
    n_boundary: int = 100


def fit_coefficients(
    bases: list[MLP],
    nu: float,
    device: torch.device,
    settings: CoefficientSettings,
    seed: int,
) -> tuple[GPTBasisModel, float]:
    model = GPTBasisModel(bases).to(device)
    optimizer = torch.optim.Adam([model.coefficients], lr=settings.lr)
    problem = BurgersProblem(nu, device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    loss = torch.tensor(float("nan"), device=device)
    for _ in range(settings.steps):
        batch = problem.sample(settings.n_interior, settings.n_boundary, generator)
        optimizer.zero_grad(set_to_none=True)
        loss = problem.loss(model, batch)
        loss.backward()
        optimizer.step()
    evaluation_batch = problem.sample(settings.n_interior, settings.n_boundary, generator)
    final_loss = problem.loss(model, evaluation_batch)
    return model, float(final_loss.detach().cpu())


def train_full_basis(
    nu: float,
    device: torch.device,
    model_factory,
    train_settings: TrainSettings,
    seed: int,
) -> MLP:
    model = model_factory().to(device)
    model, _, _ = train_model(
        model,
        BurgersProblem(nu, device),
        train_settings,
        seed,
        track_error=False,
    )
    return model


def greedy_generate_bases(
    candidate_nus: np.ndarray,
    basis_count: int,
    device: torch.device,
    model_factory,
    basis_train_settings: TrainSettings,
    coefficient_settings: CoefficientSettings,
    seed: int,
) -> tuple[list[MLP], list[float], list[dict[str, float]]]:
    """Grow GPT-PINN activations by repeatedly selecting worst meta loss."""

    candidates = [float(value) for value in np.asarray(candidate_nus).reshape(-1)]
    chosen = [candidates[len(candidates) // 2]]
    bases: list[MLP] = []
    history: list[dict[str, float]] = []
    for basis_index in range(basis_count):
        nu = chosen[basis_index]
        bases.append(
            train_full_basis(
                nu,
                device,
                model_factory,
                basis_train_settings,
                seed + 1000 * basis_index,
            )
        )
        remaining = [value for value in candidates if value not in chosen]
        if basis_index + 1 == basis_count or not remaining:
            break
        losses: list[tuple[float, float]] = []
        for candidate_index, candidate in enumerate(remaining):
            _, loss = fit_coefficients(
                bases,
                candidate,
                device,
                coefficient_settings,
                seed + 100000 * basis_index + candidate_index,
            )
            losses.append((loss, candidate))
        largest_loss, worst_nu = max(losses)
        history.append(
            {
                "basis_count": float(len(bases)),
                "largest_candidate_loss": float(largest_loss),
                "next_nu": float(worst_nu),
            }
        )
        chosen.append(worst_nu)
    return bases, chosen, history

