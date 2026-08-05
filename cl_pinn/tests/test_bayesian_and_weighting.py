import numpy as np
import pytest

from cl_pinn.data.loss_weighting import DynamicLossWeighter
from cl_pinn.search import BayesianGridSearch, LegacyContinuousBayesianSearch


def test_dynamic_loss_weighting_is_normalized_and_history_aware():
    params = np.asarray([[0.0], [1.0]])
    history = {
        ("0.0000e+00",): [4.0, 2.0],
        ("1.0000e+00",): [2.0, 2.0],
    }
    weights = DynamicLossWeighter(
        exp_coeff=1.0, exp_coeff_dynamic=1.0
    ).compute(params, history)
    assert np.isclose(sum(weights.values()), 2.0)
    assert weights[("0.0000e+00",)] > weights[("1.0000e+00",)]


def test_bayesian_grid_search_returns_untrained_grid_candidate():
    grid = np.linspace(0.0, 1.0, 6)[:, None]
    trained = {("0.0000e+00",), ("1.0000e+00",)}
    losses = {
        ("0.0000e+00",): 0.0,
        ("2.0000e-01",): 0.2,
        ("4.0000e-01",): 0.8,
        ("6.0000e-01",): 1.0,
        ("8.0000e-01",): 0.4,
        ("1.0000e+00",): 0.0,
    }
    history, result = BayesianGridSearch(kappa=2.0).search(
        grid,
        np.asarray([[0.0], [1.0]]),
        trained,
        set(),
        {},
        losses.__getitem__,
    )
    assert result.new.parameter not in trained
    assert result.new.parameter in {("2.0000e-01",), ("4.0000e-01",), ("6.0000e-01",), ("8.0000e-01",)}
    assert result.new.parameter in history
def test_bayesian_grid_search_records_gp_diagnostics():
    grid = np.linspace(0.0, 1.0, 6)[:, None]
    trained = {("0.0000e+00",), ("1.0000e+00",)}
    search = BayesianGridSearch(kappa=2.0)
    search.search(
        grid,
        np.asarray([[0.0], [1.0]]),
        trained,
        set(),
        {},
        lambda key: float(key[0]),
    )
    assert search.last_trace["mode"] == "discrete"
    assert search.last_trace["settings"]["random_state"] == 0
    assert len(search.last_trace["candidates"]) == 4
    assert set(search.last_trace["candidates"][0]) == {
        "parameter", "mean", "std", "acquisition"
    }


def test_legacy_continuous_search_is_seeded_and_aligns_to_grid():
    pytest.importorskip("bayes_opt")
    grid = np.linspace(0.0, 1.0, 6)[:, None]
    trained = {("0.0000e+00",), ("1.0000e+00",)}

    def loss(key):
        value = float(key[0])
        return 1.0 - (value - 0.6) ** 2

    search = LegacyContinuousBayesianSearch(
        kappa=2.0, n_iter=2, random_state=17
    )
    history, first = search.search(
        grid, np.asarray([[0.0], [1.0]]), trained, set(), {}, loss
    )
    _, second = search.search(
        grid, np.asarray([[0.0], [1.0]]), trained, set(), {}, loss
    )
    assert first.new.parameter == second.new.parameter
    assert first.new.parameter not in trained
    assert first.new.parameter in history
    assert search.last_trace["settings"]["random_state"] == 17
    assert search.last_trace["settings"]["gp_recreated_each_search_event"] is True
    assert search.last_trace["settings"]["length_scale_fitted"] is not None
    assert search.last_trace["settings"]["gp_kernel_fitted"] is not None
    assert len(search.last_trace["optimizer_evaluations"]) == 2
