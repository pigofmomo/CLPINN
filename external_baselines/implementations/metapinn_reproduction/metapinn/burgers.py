from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class BurgersBatch:
    interior: torch.Tensor
    initial_x: torch.Tensor
    boundary: torch.Tensor


class BurgersProblem:
    """Viscous Burgers task family from Penwarden et al. (2023)."""

    def __init__(self, nu: float, device: torch.device, dtype: torch.dtype = torch.float32):
        if not 0.0 < nu:
            raise ValueError("viscosity must be positive")
        self.nu = float(nu)
        self.device = device
        self.dtype = dtype

    def sample(self, n_interior: int, n_boundary: int, generator: torch.Generator) -> BurgersBatch:
        interior = torch.rand(
            (n_interior, 2), generator=generator, device="cpu", dtype=self.dtype
        )
        interior[:, 0] = 2.0 * interior[:, 0] - 1.0
        interior = interior.to(self.device).requires_grad_(True)

        n_initial = max(1, n_boundary // 2)
        initial_x = 2.0 * torch.rand(
            (n_initial, 1), generator=generator, device="cpu", dtype=self.dtype
        ) - 1.0
        initial_x = initial_x.to(self.device)

        n_side = max(1, n_boundary - n_initial)
        boundary_t = torch.rand(
            (n_side, 1), generator=generator, device="cpu", dtype=self.dtype
        ).to(self.device)
        signs = torch.ones_like(boundary_t)
        signs[::2] = -1.0
        boundary = torch.cat((signs, boundary_t), dim=1)
        return BurgersBatch(interior=interior, initial_x=initial_x, boundary=boundary)

    def sample_fixed_lhs(
        self, n_interior: int, n_boundary: int, seed: int
    ) -> BurgersBatch:
        """Create one fixed Latin-hypercube training set as in the paper."""

        rng = np.random.default_rng(seed)
        unit = np.empty((n_interior, 2), dtype=np.float32)
        for dimension in range(2):
            strata = (
                rng.permutation(n_interior)
                + rng.random(n_interior)
            ) / n_interior
            unit[:, dimension] = strata
        unit[:, 0] = 2.0 * unit[:, 0] - 1.0
        interior = torch.as_tensor(
            unit, dtype=self.dtype, device=self.device
        ).requires_grad_(True)

        n_initial = max(1, n_boundary // 2)
        initial_x = torch.as_tensor(
            2.0 * rng.random((n_initial, 1)) - 1.0,
            dtype=self.dtype,
            device=self.device,
        )
        n_side = max(1, n_boundary - n_initial)
        boundary_t = torch.as_tensor(
            rng.random((n_side, 1)), dtype=self.dtype, device=self.device
        )
        signs = torch.ones_like(boundary_t)
        signs[::2] = -1.0
        boundary = torch.cat((signs, boundary_t), dim=1)
        return BurgersBatch(
            interior=interior, initial_x=initial_x, boundary=boundary
        )

    def losses(self, model: torch.nn.Module, batch: BurgersBatch) -> dict[str, torch.Tensor]:
        xt = batch.interior
        u = model(xt)
        gradient = torch.autograd.grad(
            u,
            xt,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True,
        )[0]
        u_x = gradient[:, 0:1]
        u_t = gradient[:, 1:2]
        u_xx = torch.autograd.grad(
            u_x,
            xt,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
            retain_graph=True,
        )[0][:, 0:1]
        residual = u_t + u * u_x - self.nu * u_xx

        initial_xt = torch.cat((batch.initial_x, torch.zeros_like(batch.initial_x)), dim=1)
        initial_target = -torch.sin(torch.pi * batch.initial_x)
        initial_residual = model(initial_xt) - initial_target
        boundary_residual = model(batch.boundary)

        return {
            "pde": torch.mean(residual.square()),
            "initial": torch.mean(initial_residual.square()),
            "boundary": torch.mean(boundary_residual.square()),
        }

    def loss(self, model: torch.nn.Module, batch: BurgersBatch) -> torch.Tensor:
        return sum(self.losses(model, batch).values())


def cole_hopf_reference(
    nu: float,
    x: np.ndarray,
    t: np.ndarray,
    modes: int = 256,
    quadrature_points: int = 1024,
) -> np.ndarray:
    """Evaluate the exact Cole-Hopf solution through a Neumann heat expansion.

    The initial Cole-Hopf potential is scaled by a constant before quadrature;
    that scale cancels in ``-2*nu*phi_x/phi`` and improves numerical stability.
    """

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    if x.shape != t.shape:
        raise ValueError("x and t must have identical shapes")

    q_nodes, q_weights = np.polynomial.legendre.leggauss(quadrature_points)
    exponent = -np.cos(np.pi * q_nodes) / (2.0 * np.pi * nu)
    phi0 = np.exp(exponent - np.max(exponent))

    n = np.arange(modes + 1, dtype=np.float64)
    basis_q = np.cos(np.pi * np.outer(q_nodes + 1.0, n) / 2.0)
    # Norm is 2 for the constant mode and 1 for all higher Neumann modes.
    coefficients = (q_weights[:, None] * phi0[:, None] * basis_q).sum(axis=0)
    coefficients[0] *= 0.5

    angles = np.pi * np.outer(x + 1.0, n) / 2.0
    decay = np.exp(-nu * (np.pi * n / 2.0)[None, :] ** 2 * t[:, None])
    phi_terms = coefficients[None, :] * np.cos(angles) * decay
    phi = phi_terms.sum(axis=1)
    phi_x = (
        coefficients[None, 1:]
        * (-(np.pi * n[1:] / 2.0))[None, :]
        * np.sin(angles[:, 1:])
        * decay[:, 1:]
    ).sum(axis=1)
    return -2.0 * nu * phi_x / np.maximum(phi, np.finfo(np.float64).tiny)
