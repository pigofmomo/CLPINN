import hashlib

import numpy as np
import pytest
import torch

from cl_pinn.data import ParamTimePDE
from archive.deepxde_old.data import ParamTimePDE as LegacyParamTimePDE
from cl_pinn.experiment_config import reset_global_config
from cl_pinn.experiments.param_pde.Burgers.Burgers_param import get_model


def array_digest(values):
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def make_data(strategy, fixed=None):
    seed = 731
    reset_global_config(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = {
        "num_domain": 10,
        "num_boundary": 4,
        "num_initial": 4,
        "num_params": 4 if strategy == "fixed_random" else 2,
        "layers": [8],
        "adam_iterations": 0,
        "lbfgs_iterations": 0,
    }
    return get_model(
        config,
        x_params_fixed=fixed,
        param_selected_strategy=strategy,
        max_replay_num_params=4 if strategy.endswith("_replay") else None,
    ).data


def make_legacy_equivalent(data):
    np.random.seed(731)
    return LegacyParamTimePDE(
        data.geom,
        data.paramdomain,
        data.pde,
        data.bcs,
        num_domain=data.num_domain,
        num_boundary=data.num_boundary,
        num_initial=data.num_initial,
        num_test=data.num_test,
        num_params=data.num_params,
        train_distribution=data.train_distribution,
        anchors=data.anchors,
        exclusions=data.exclusions,
        solution=data.soln,
        auxiliary_var_function=data.auxiliary_var_fn,
        x_params_fixed=data.x_params_fixed,
        param_select_strategy=data.param_select_strategy,
        max_replay_num_params=data.max_replay_num_params,
    )


@pytest.mark.parametrize(
    "strategy,fixed",
    [
        ("uniform", None),
        ("fixed", np.asarray([[0.01], [1.0]], dtype=np.float32)),
        ("fixed_random", np.asarray([[0.01], [1.0]], dtype=np.float32)),
    ],
)
def test_minimal_data_matches_submitted_implementation(strategy, fixed):
    migrated = make_data(strategy, fixed)
    assert type(migrated) is ParamTimePDE

    legacy = make_legacy_equivalent(migrated)
    np.testing.assert_array_equal(migrated.x_params, legacy.x_params)
    np.testing.assert_array_equal(migrated.train_x_all, legacy.train_x_all)
    np.testing.assert_array_equal(migrated.x_corrds, legacy.x_corrds)
    np.testing.assert_allclose(migrated.train_x, legacy.train_x, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(
        migrated.x_all_loss_weight, legacy.x_all_loss_weight
    )
    expected_num_bcs = [24, 28] if strategy == "fixed_random" else [12, 14]
    expected_shape = (1324, 3) if strategy == "fixed_random" else (662, 3)
    expected_hash = (
        "94d80d27b8c478754de3184169887c00118fb8bcd8137bb9cadc0373bc3b63eb"
        if strategy == "fixed_random"
        else "a885d3b435589c4e4eafef192d82958d9fc3608e3d4b345a7053dee3697f20b4"
    )
    assert migrated.num_bcs == legacy.num_bcs == expected_num_bcs
    assert migrated.num_bcs_single == legacy.num_bcs_single == [6, 7]
    assert migrated.train_x.shape == legacy.train_x.shape == expected_shape

    assert array_digest(migrated.train_x) == expected_hash


def test_active_greedy_uses_migrated_data():
    data = make_data("active_greedy")
    assert type(data) is ParamTimePDE
    np.testing.assert_allclose(data.x_params, [[0.01], [1.0]], rtol=0, atol=1e-7)


def test_greedy_replay_uses_migrated_data():
    data = make_data("active_greedy_replay")
    assert type(data) is ParamTimePDE
    np.testing.assert_allclose(data.x_params, [[0.01], [1.0]], rtol=0, atol=1e-7)


def test_fixed_strategy_requires_explicit_parameters():
    with pytest.raises(ValueError, match="x_params_fixed"):
        make_data("fixed")


def test_pde_without_boundary_conditions_has_numeric_weights():
    from cl_pinn import geometry
    from cl_pinn.data import ParamPDE

    spatial = geometry.Rectangle([0.0, 0.0], [1.0, 1.0])
    parameter = geometry.Parameter2D([1.0, 2.0], [2.0, 3.0])
    parameter.set_grid_points(
        np.asarray([[1.0], [2.0]]), np.asarray([[2.0], [3.0]])
    )
    data = ParamPDE(
        spatial,
        parameter,
        lambda x, y: y,
        [],
        num_domain=4,
        num_params=4,
        train_distribution="uniform",
        param_select_strategy="uniform",
    )
    assert data.x_all_loss_weight.dtype == np.float32
    assert data.x_all_loss_weight.shape == (len(data.train_x), 1)
