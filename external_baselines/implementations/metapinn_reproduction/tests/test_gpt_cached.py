from __future__ import annotations

import unittest

import numpy as np
import torch

from metapinn.burgers import BurgersProblem
from metapinn.gpt_pinn_cached import (
    FrozenBasisCombination,
    coefficient_loss,
    fit_cached_coefficients_backtracking,
    interpolation_coefficients,
    precompute_basis_cache,
)
from metapinn.model import MLP


class CachedGPTPINNTests(unittest.TestCase):
    def test_interpolation_initialization(self) -> None:
        device = torch.device("cpu")
        exact = interpolation_coefficients([0.1, 0.5, 0.9], 0.5, device)
        np.testing.assert_allclose(exact.numpy(), [0.0, 1.0, 0.0])
        between = interpolation_coefficients([0.1, 0.5, 0.9], 0.3, device)
        np.testing.assert_allclose(between.numpy(), [0.5, 0.5, 0.0], atol=1e-7)
        self.assertAlmostEqual(float(between.sum()), 1.0)

    def test_cached_loss_matches_direct_autodiff_loss(self) -> None:
        torch.manual_seed(11)
        device = torch.device("cpu")
        bases = [MLP(hidden_layers=2, width=4), MLP(hidden_layers=2, width=4)]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(23)
        problem = BurgersProblem(0.07, device)
        batch = problem.sample(24, 10, generator)
        cache = precompute_basis_cache(bases, batch)
        coefficients = torch.tensor([0.4, 0.6])
        cached = coefficient_loss(cache, coefficients, problem.nu)
        direct = problem.loss(FrozenBasisCombination(bases, coefficients), batch)
        torch.testing.assert_close(cached, direct, rtol=2e-5, atol=2e-6)

    def test_backtracking_never_increases_cached_loss(self) -> None:
        torch.manual_seed(17)
        device = torch.device("cpu")
        bases = [MLP(hidden_layers=2, width=4), MLP(hidden_layers=2, width=4)]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(29)
        problem = BurgersProblem(0.05, device)
        cache = precompute_basis_cache(bases, problem.sample(20, 10, generator))
        initial = interpolation_coefficients([0.1, 0.9], 0.4, device)
        initial_loss = coefficient_loss(cache, initial, problem.nu)
        _, final_loss, diagnostics = fit_cached_coefficients_backtracking(
            cache, [0.1, 0.9], 0.4, problem.nu, 25, 10.0
        )
        self.assertLessEqual(final_loss, float(initial_loss))
        self.assertGreater(int(diagnostics["total_backtracks"]), 0)


if __name__ == "__main__":
    unittest.main()
