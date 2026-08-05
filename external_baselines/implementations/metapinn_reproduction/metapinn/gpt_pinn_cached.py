from __future__ import annotations

"""Cached GPT-PINN coefficient optimization following the official Burgers design.

The full PINNs remain frozen.  Their values and first/second derivatives on one
fixed collocation batch are precomputed, so optimizing a new task only updates
the small vector of outer coefficients.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .burgers import BurgersBatch


@dataclass(frozen=True)
class BasisCache:
    value: torch.Tensor
    value_x: torch.Tensor
    value_t: torch.Tensor
    value_xx: torch.Tensor
    initial_value: torch.Tensor
    boundary_value: torch.Tensor
    initial_target: torch.Tensor

    def first(self, count: int) -> "BasisCache":
        if not 0 < count <= self.value.shape[1]:
            raise ValueError("invalid basis count")
        return BasisCache(
            value=self.value[:, :count],
            value_x=self.value_x[:, :count],
            value_t=self.value_t[:, :count],
            value_xx=self.value_xx[:, :count],
            initial_value=self.initial_value[:, :count],
            boundary_value=self.boundary_value[:, :count],
            initial_target=self.initial_target,
        )


class FrozenBasisCombination(nn.Module):
    def __init__(self, bases: list[nn.Module], coefficients: torch.Tensor):
        super().__init__()
        if not bases or len(bases) != coefficients.numel():
            raise ValueError("bases and coefficients must have the same non-zero length")
        self.bases = nn.ModuleList(bases)
        for basis in self.bases:
            basis.requires_grad_(False)
        self.register_buffer("coefficients", coefficients.detach().reshape(-1))

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        values = torch.cat([basis(xt) for basis in self.bases], dim=1)
        return values @ self.coefficients[:, None]

    def forward_fixed_parameter(
        self, xt: torch.Tensor, _normalized_parameter: torch.Tensor
    ) -> torch.Tensor:
        return self(xt)


def precompute_basis_cache(bases: list[nn.Module], batch: BurgersBatch) -> BasisCache:
    if not bases:
        raise ValueError("at least one basis is required")
    values = []
    values_x = []
    values_t = []
    values_xx = []
    initial_values = []
    boundary_values = []
    initial_xt = torch.cat((batch.initial_x, torch.zeros_like(batch.initial_x)), dim=1)
    initial_target = -torch.sin(torch.pi * batch.initial_x)
    for basis in bases:
        basis.requires_grad_(False)
        xt = batch.interior.detach().clone().requires_grad_(True)
        value = basis(xt)
        gradient = torch.autograd.grad(
            value,
            xt,
            grad_outputs=torch.ones_like(value),
            create_graph=True,
        )[0]
        value_x = gradient[:, 0:1]
        value_t = gradient[:, 1:2]
        value_xx = torch.autograd.grad(
            value_x,
            xt,
            grad_outputs=torch.ones_like(value_x),
        )[0][:, 0:1]
        values.append(value.detach())
        values_x.append(value_x.detach())
        values_t.append(value_t.detach())
        values_xx.append(value_xx.detach())
        with torch.no_grad():
            initial_values.append(basis(initial_xt))
            boundary_values.append(basis(batch.boundary))
    return BasisCache(
        value=torch.cat(values, dim=1),
        value_x=torch.cat(values_x, dim=1),
        value_t=torch.cat(values_t, dim=1),
        value_xx=torch.cat(values_xx, dim=1),
        initial_value=torch.cat(initial_values, dim=1),
        boundary_value=torch.cat(boundary_values, dim=1),
        initial_target=initial_target,
    )


def interpolation_coefficients(
    basis_parameters: list[float], target_parameter: float, device: torch.device
) -> torch.Tensor:
    parameters = np.asarray(basis_parameters, dtype=np.float64)
    if parameters.size == 0:
        raise ValueError("at least one basis parameter is required")
    coefficients = torch.zeros(parameters.size, dtype=torch.float32, device=device)
    if parameters.size == 1:
        coefficients[0] = 1.0
        return coefficients
    distances = np.abs(parameters - float(target_parameter))
    first, second = np.argsort(distances)[:2]
    if distances[first] == 0.0:
        coefficients[first] = 1.0
        return coefficients
    denominator = distances[first] + distances[second]
    coefficients[first] = float(distances[second] / denominator)
    coefficients[second] = float(distances[first] / denominator)
    return coefficients


def coefficient_loss(cache: BasisCache, coefficients: torch.Tensor, physical_nu: float) -> torch.Tensor:
    c = coefficients[:, None]
    value = cache.value @ c
    value_x = cache.value_x @ c
    residual = cache.value_t @ c + value * value_x - float(physical_nu) * (cache.value_xx @ c)
    initial_residual = cache.initial_value @ c - cache.initial_target
    boundary_residual = cache.boundary_value @ c
    return residual.square().mean() + initial_residual.square().mean() + boundary_residual.square().mean()


def fit_cached_coefficients(
    cache: BasisCache,
    basis_parameters: list[float],
    target_parameter: float,
    physical_nu: float,
    steps: int,
    learning_rate: float,
) -> tuple[torch.Tensor, float]:
    if steps < 0 or learning_rate <= 0:
        raise ValueError("steps must be non-negative and learning_rate positive")
    coefficients = interpolation_coefficients(
        basis_parameters, target_parameter, cache.value.device
    ).requires_grad_(True)
    for _ in range(steps):
        loss = coefficient_loss(cache, coefficients, physical_nu)
        gradient = torch.autograd.grad(loss, coefficients)[0]
        with torch.no_grad():
            coefficients.add_(gradient, alpha=-learning_rate)
    final_loss = coefficient_loss(cache, coefficients, physical_nu)
    return coefficients.detach(), float(final_loss.detach().cpu())


def fit_cached_coefficients_backtracking(
    cache: BasisCache,
    basis_parameters: list[float],
    target_parameter: float,
    physical_nu: float,
    steps: int,
    initial_learning_rate: float,
    armijo_fraction: float = 1e-4,
    maximum_backtracks: int = 20,
) -> tuple[torch.Tensor, float, dict[str, int | float | bool]]:
    """Gradient descent with deterministic Armijo backtracking.

    This keeps the official interpolation initialization and nominal step size,
    while preventing a reduced-budget basis set from taking a loss-increasing
    coefficient update.
    """

    if steps < 0 or initial_learning_rate <= 0:
        raise ValueError("steps must be non-negative and learning rate positive")
    coefficients = interpolation_coefficients(
        basis_parameters, target_parameter, cache.value.device
    ).requires_grad_(True)
    accepted_steps = 0
    total_backtracks = 0
    stopped_nonfinite = False
    smallest_accepted_rate = initial_learning_rate
    current_loss = coefficient_loss(cache, coefficients, physical_nu)
    for _ in range(steps):
        gradient = torch.autograd.grad(current_loss, coefficients)[0]
        gradient_norm_squared = gradient.square().sum()
        if not torch.isfinite(current_loss) or not torch.isfinite(gradient_norm_squared):
            stopped_nonfinite = True
            break
        rate = initial_learning_rate
        accepted = False
        for backtrack in range(maximum_backtracks + 1):
            candidate = coefficients.detach() - rate * gradient.detach()
            candidate_loss = coefficient_loss(cache, candidate, physical_nu)
            threshold = current_loss.detach() - armijo_fraction * rate * gradient_norm_squared.detach()
            if torch.isfinite(candidate_loss) and candidate_loss <= threshold:
                coefficients = candidate.requires_grad_(True)
                current_loss = coefficient_loss(cache, coefficients, physical_nu)
                accepted = True
                accepted_steps += 1
                total_backtracks += backtrack
                smallest_accepted_rate = min(smallest_accepted_rate, rate)
                break
            rate *= 0.5
        if not accepted:
            break
    diagnostics: dict[str, int | float | bool] = {
        "requested_steps": steps,
        "accepted_steps": accepted_steps,
        "total_backtracks": total_backtracks,
        "smallest_accepted_learning_rate": smallest_accepted_rate,
        "stopped_nonfinite": stopped_nonfinite,
    }
    return coefficients.detach(), float(current_loss.detach().cpu()), diagnostics
