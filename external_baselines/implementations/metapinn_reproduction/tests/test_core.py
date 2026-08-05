from __future__ import annotations

import unittest

import numpy as np
import torch

from metapinn.burgers import BurgersProblem, cole_hopf_reference
from metapinn.model import MLP, flatten_parameters, load_flat_parameters
from metapinn.dats_hyperpinn import DATSOfficialHyperPINN
from metapinn.p2inn import (
    FixedParameterModel,
    HyperPINN,
    P2INN,
    PaperShapeP2INN,
)
from metapinn.surrogate import WeightRBF, WeightSpline
from run_minibatch_burgers import validate_reference


class ModelTests(unittest.TestCase):
    def test_hyperpinn_supports_physics_second_derivatives(self) -> None:
        model = HyperPINN(
            target_width=4,
            target_hidden_layers=2,
            hyper_width=5,
            hyper_hidden_layers=2,
        )
        fixed = FixedParameterModel(model, nu=0.2, nu_min=0.01, nu_max=1.0)
        points = torch.randn(6, 2, requires_grad=True)
        prediction = fixed(points)
        first = torch.autograd.grad(prediction.sum(), points, create_graph=True)[0]
        second_x = torch.autograd.grad(first[:, 0].sum(), points, create_graph=True)[0][:, 0]
        loss = prediction.square().mean() + first.square().mean() + second_x.square().mean()
        loss.backward()
        self.assertEqual(prediction.shape, (6, 1))
        self.assertGreater(float(prediction.detach().std()), 1e-4)
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_fixed_lhs_batch_is_deterministic_and_in_domain(self) -> None:
        problem = BurgersProblem(0.02, torch.device("cpu"))
        first = problem.sample_fixed_lhs(32, 20, seed=11)
        second = problem.sample_fixed_lhs(32, 20, seed=11)
        self.assertTrue(torch.equal(first.interior, second.interior))
        self.assertTrue(torch.all(first.interior[:, 0] >= -1.0))
        self.assertTrue(torch.all(first.interior[:, 0] <= 1.0))
        self.assertTrue(torch.all(first.interior[:, 1] >= 0.0))
        self.assertTrue(torch.all(first.interior[:, 1] <= 1.0))

    def test_paper_shape_p2inn_is_opt_in_and_larger_than_pilot(self) -> None:
        pilot = P2INN(width=50, encoder_width=100)
        paper = PaperShapeP2INN(width=50, encoder_width=150)
        inputs = torch.randn(4, 2)
        parameters = torch.randn(4, 1)
        self.assertEqual(pilot(inputs, parameters).shape, (4, 1))
        self.assertEqual(paper(inputs, parameters).shape, (4, 1))
        self.assertGreater(
            sum(parameter.numel() for parameter in paper.parameters()),
            sum(parameter.numel() for parameter in pilot.parameters()),
        )

    def test_dats_official_hyperpinn_shape_and_physics_derivatives(self) -> None:
        model = DATSOfficialHyperPINN(p_min=0.01, p_max=1.0)
        self.assertEqual(model.target_parameter_count, 393)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 9689)
        fixed = FixedParameterModel(model, nu=0.2, nu_min=0.01, nu_max=1.0)
        points = torch.randn(5, 2, requires_grad=True)
        prediction = fixed(points)
        first = torch.autograd.grad(prediction.sum(), points, create_graph=True)[0]
        second_x = torch.autograd.grad(first[:, 0].sum(), points, create_graph=True)[0][:, 0]
        (prediction.square().mean() + first.square().mean() + second_x.square().mean()).backward()
        self.assertEqual(prediction.shape, (5, 1))
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_flat_parameter_round_trip(self) -> None:
        torch.manual_seed(7)
        model = MLP(hidden_layers=2, width=4)
        vector = flatten_parameters(model)
        restored = MLP(hidden_layers=2, width=4)
        load_flat_parameters(restored, vector)
        self.assertTrue(np.array_equal(vector, flatten_parameters(restored)))

    def test_weight_spline_reproduces_linear_weights(self) -> None:
        parameters = np.array([0.0, 0.5, 1.0])
        weights = np.column_stack((2.0 * parameters + 1.0, -parameters + 3.0))
        spline = WeightSpline(parameters, weights)
        np.testing.assert_allclose(spline(0.25), np.array([1.5, 2.75]), atol=1e-12)
        np.testing.assert_allclose(
            spline(-0.1), np.array([0.8, 3.1]), atol=1e-12
        )

    def test_weight_rbf_reproduces_affine_weights_in_two_dimensions(self) -> None:
        parameters = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.2]]
        )
        weights = np.column_stack(
            (
                2.0 * parameters[:, 0] - parameters[:, 1] + 0.5,
                -parameters[:, 0] + 3.0 * parameters[:, 1] - 2.0,
            )
        )
        surrogate = WeightRBF(
            parameters,
            weights,
            lower=np.array([0.0, 0.0]),
            upper=np.array([1.0, 1.0]),
            smoothing=0.0,
        )
        target = np.array([0.25, 0.75])
        expected = np.array([0.25, 0.0])
        np.testing.assert_allclose(surrogate(target), expected, atol=1e-10)

    def test_cole_hopf_honors_initial_and_boundary_values(self) -> None:
        nu = 0.02
        x = np.linspace(-1.0, 1.0, 101)
        at_initial = cole_hopf_reference(nu, x, np.zeros_like(x), modes=256, quadrature_points=1024)
        np.testing.assert_allclose(at_initial, -np.sin(np.pi * x), atol=2e-6)
        boundaries = cole_hopf_reference(
            nu,
            np.array([-1.0, 1.0, -1.0, 1.0]),
            np.array([0.1, 0.1, 0.8, 0.8]),
        )
        np.testing.assert_allclose(boundaries, 0.0, atol=1e-10)

    def test_minibatch_reference_guard_rejects_small_viscosity_cancellation(self) -> None:
        self.assertLessEqual(validate_reference(0.02), 1.01)
        with self.assertRaises(SystemExit):
            validate_reference(0.01)


if __name__ == "__main__":
    unittest.main()
