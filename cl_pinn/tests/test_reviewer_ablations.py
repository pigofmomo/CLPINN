from types import SimpleNamespace
import importlib

import numpy as np
import pytest
import torch

import cl_pinn.config as cfg
from cl_pinn.experiment_config import (
    apply_weighting_switches,
    reset_global_config,
)
from cl_pinn.experiments.reviewer_ablations.replay_sampling import (
    configure_replay_sampling,
)
from cl_pinn.experiments.reviewer_ablations.weight_only import (
    configure_fixed_weight_refresh,
)
from cl_pinn.experiments.reviewer_ablations.subnetwork import (
    configure_acr2_defaults,
    freeze_parameter_branch,
    resolve_parameter_regularization_stages,
)
from cl_pinn.nn import FNN, ParamFNN


def make_data():
    return SimpleNamespace(
        x_corrds=np.arange(12, dtype=np.float32).reshape(6, 2),
        x_corrds_sparse=np.ones((2, 2), dtype=np.float32),
        x_bc=[np.arange(8, dtype=np.float32).reshape(4, 2)],
        x_bc_sparse=[np.ones((1, 2), dtype=np.float32)],
    )


def test_legacy_sparse_replay_is_unchanged():
    data = make_data()
    sparse = data.x_corrds_sparse.copy()
    configure_replay_sampling(data, "legacy_sparse")
    np.testing.assert_array_equal(data.x_corrds_sparse, sparse)


def test_zero_replay_has_no_sparse_training_points():
    data = configure_replay_sampling(make_data(), "zero")
    assert data.x_corrds_sparse.shape == (0, 2)
    assert data.x_bc_sparse[0].shape == (0, 2)


def test_full_replay_copies_all_training_points():
    data = configure_replay_sampling(make_data(), "full")
    np.testing.assert_array_equal(data.x_corrds_sparse, data.x_corrds)
    np.testing.assert_array_equal(data.x_bc_sparse[0], data.x_bc[0])
    assert data.x_corrds_sparse is not data.x_corrds


@pytest.mark.parametrize("mode, expected_rows", [("zero", 0), ("full", 6)])
def test_function_replay_without_boundary_arrays(mode, expected_rows):
    data = SimpleNamespace(
        x_corrds=np.arange(12, dtype=np.float32).reshape(6, 2),
        x_corrds_sparse=np.ones((2, 2), dtype=np.float32),
    )
    configure_replay_sampling(data, mode)
    assert data.x_corrds_sparse.shape == (expected_rows, 2)


def test_unknown_replay_mode_is_rejected():
    with pytest.raises(ValueError, match="Unsupported replay sample mode"):
        configure_replay_sampling(make_data(), "unknown")


def test_weight_only_refresh_does_not_query_or_select_candidates():
    class Data:
        x_param_coords_dict = {(0.1,): np.ones((2, 1)), (0.9,): np.ones((2, 1))}
        x_param_loss_dict = {(0.1,): [3.0]}
        param_select_strategy = "fixed"
        parameter_sampler = object()

        def train_next_batch(self):
            return None

    model = SimpleNamespace(
        data=Data(),
        _bayesian_search=SimpleNamespace(last_trace=None),
        get_param_residue=lambda parameter: 1.0 + parameter[0],
    )
    configure_fixed_weight_refresh(model)
    history, selection = model.set_loss_dict_bayesian()
    assert history[(0.1,)] == [3.0, 1.1]
    assert history[(0.9,)] == [1.9]
    assert selection[0][0] is None
    assert model._bayesian_search.last_trace["counts"]["optimizer_evaluations"] == 0


def test_freeze_parameter_branch_is_explicit_and_local():
    network = ParamFNN([[[2, 3], [1, 3]], 3, 1], "tanh", "Glorot uniform")
    frozen = freeze_parameter_branch(network)
    assert frozen == 6
    assert all(not parameter.requires_grad for parameter in network.linears_params.parameters())
    assert all(parameter.requires_grad for parameter in network.linears_coords.parameters())
    assert all(parameter.requires_grad for parameter in network.linears_shared.parameters())

    # DeepXDE's metric path re-enables the entire network. The freeze must
    # survive that toggle and still yield exactly zero branch gradients.
    network.requires_grad_()
    network(torch.randn(4, 3)).sum().backward()
    assert all(
        torch.count_nonzero(parameter.grad) == 0
        for parameter in network.linears_params.parameters()
    )
    assert any(
        torch.count_nonzero(parameter.grad) > 0
        for parameter in network.linears_shared.parameters()
    )


def test_freeze_parameter_branch_rejects_plain_fnn():
    with pytest.raises(ValueError, match="ParamFNN"):
        freeze_parameter_branch(FNN([3, 3, 1], "tanh", "Glorot uniform"))


def test_adam_only_regularization_does_not_implicitly_freeze_lbfgs():
    assert resolve_parameter_regularization_stages(3e-4) == (3e-4, 3e-4)
    assert resolve_parameter_regularization_stages(3e-4, adam_only=True) == (
        3e-4,
        None,
    )
    assert resolve_parameter_regularization_stages(None, adam_only=True) == (
        None,
        None,
    )


def test_acr2_defaults_include_param_fnn_decay_and_lbfgs_freeze():
    config = configure_acr2_defaults({}, 1e-3)
    assert config["regularize"] == 1e-3
    assert config["optimizer_regularize_param"] == 1e-3
    assert config["optimizer_regularize_adam_only"] is False
    assert "ParamFNN" in config["acr2_subnetwork_policy"]
    assert resolve_parameter_regularization_stages(
        config["optimizer_regularize_param"],
        adam_only=config["optimizer_regularize_adam_only"],
    ) == (1e-3, 1e-3)


def test_acr2_default_rejects_nonpositive_regularization():
    with pytest.raises(ValueError, match="must be positive"):
        configure_acr2_defaults({}, 0)


def test_training_and_search_weighting_switches_are_independent():
    reset_global_config()

    def training_weight(values):
        return values

    def search_weight(loss, parameter):
        return loss

    cfg.exp_coeff = 2
    cfg.exp_coeff_dynamic = -2
    apply_weighting_switches(
        apply_training_balance=False,
        apply_search_balance=True,
        training_weight_func=training_weight,
        search_weight_func=search_weight,
    )
    assert cfg.loss_weight_func is None
    assert cfg.exp_coeff == 0
    assert cfg.exp_coeff_dynamic == 0
    assert cfg.active_search_func is search_weight

    apply_weighting_switches(
        apply_training_balance=True,
        apply_search_balance=False,
        training_weight_func=training_weight,
        search_weight_func=search_weight,
    )
    assert cfg.loss_weight_func is training_weight
    assert cfg.active_search_func is None


def test_missing_equation_search_weight_rejects_enable_but_allows_disable():
    reset_global_config()
    apply_weighting_switches(apply_search_balance=False)
    assert cfg.active_search_func is None
    with pytest.raises(ValueError, match="no existing search weight function"):
        apply_weighting_switches(apply_search_balance=True)


@pytest.mark.parametrize(
    "module_name, function_name",
    [
        (
            "cl_pinn.experiments.param_pde.continuous_function.Schaffer_param",
            "run_Schaffer",
        ),
        (
            "cl_pinn.experiments.param_pde.Burgers.Burgers_param",
            "run_Burgers",
        ),
        (
            "cl_pinn.experiments.param_pde.Allen-Cahn.Allen_Cahn_param",
            "run_Allen_Cahn",
        ),
        (
            "cl_pinn.experiments.param_pde.Kovasznay.Kovasznay_flow_param",
            "run_Kovasznay_flow",
        ),
        (
            "cl_pinn.experiments.param_pde.Poisson.poisson2d_param",
            "run_Poisson2d",
        ),
    ],
)
@pytest.mark.parametrize(
    "method",
    ["active_cl", "active_cl_replay", "active_cl_replay_regularize"],
)
def test_active_methods_accept_one_shared_weight_configuration(
    module_name,
    function_name,
    method,
):
    run = getattr(importlib.import_module(module_name), function_name)
    run(
        method,
        run_indices=[],
        post_process=False,
        search_overrides={
            "apply_training_balance": False,
            "apply_search_balance": False,
            "use_pde_loss": True,
        },
    )
    assert cfg.loss_weight_func is None
    assert cfg.exp_coeff == 0
    assert cfg.exp_coeff_dynamic == 0
    assert cfg.active_search_func is None
    assert cfg.use_pde_loss is True


@pytest.mark.parametrize(
    "module_name, function_name, extra_overrides",
    [
        (
            "cl_pinn.experiments.param_pde.continuous_function.Schaffer_param",
            "run_Schaffer",
            {"balance_exponent": 1.5},
        ),
        (
            "cl_pinn.experiments.param_pde.Burgers.Burgers_param",
            "run_Burgers",
            {"balance_exponent": 2.0},
        ),
        (
            "cl_pinn.experiments.param_pde.Allen-Cahn.Allen_Cahn_param",
            "run_Allen_Cahn",
            {},
        ),
        (
            "cl_pinn.experiments.param_pde.Kovasznay.Kovasznay_flow_param",
            "run_Kovasznay_flow",
            {},
        ),
    ],
)
@pytest.mark.parametrize(
    "method",
    ["active_cl", "active_cl_replay", "active_cl_replay_regularize"],
)
def test_existing_weight_functions_can_be_enabled_from_the_same_case_config(
    module_name,
    function_name,
    extra_overrides,
    method,
):
    run = getattr(importlib.import_module(module_name), function_name)
    shared_overrides = {
        "apply_training_balance": True,
        "apply_search_balance": True,
        "loss_transform_policy": "always",
        "use_pde_loss": False,
        **extra_overrides,
    }
    run(
        method,
        run_indices=[],
        post_process=False,
        search_overrides=shared_overrides,
    )
    assert cfg.loss_weight_func is not None
    assert cfg.active_search_func is not None
    assert cfg.loss_transform_policy == "always"
    assert cfg.use_pde_loss is False


@pytest.mark.parametrize(
    "exponent, expected",
    [(1.0, np.log10(100.0)), (0.0, 1.0), (0.5, np.sqrt(np.log10(100.0))), (-1.0, 0.5)],
)
def test_kovasznay_prior_sensitivity_is_opt_in_and_auditable(exponent, expected):
    module = importlib.import_module(
        "cl_pinn.experiments.param_pde.Kovasznay.Kovasznay_flow_param"
    )
    module.run_Kovasznay_flow(
        "active_cl",
        run_indices=[],
        post_process=False,
        search_overrides={
            "apply_training_balance": True,
            "apply_search_balance": True,
            "loss_transform_policy": "always",
            "balance_exponent": exponent,
        },
    )
    assert cfg.loss_weight_func.keywords["exponent"] == exponent
    assert cfg.active_search_func.keywords["exponent"] == exponent
    np.testing.assert_allclose(
        cfg.loss_weight_func(np.array([[100.0]], dtype=np.float32)),
        [expected],
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "module_name, function_name, expected_regularization",
    [
        (
            "cl_pinn.experiments.param_pde.continuous_function.Schaffer_param",
            "run_Schaffer",
            1e-2,
        ),
        (
            "cl_pinn.experiments.param_pde.Burgers.Burgers_param",
            "run_Burgers",
            1e-3,
        ),
        (
            "cl_pinn.experiments.param_pde.Allen-Cahn.Allen_Cahn_param",
            "run_Allen_Cahn",
            1e-3,
        ),
        (
            "cl_pinn.experiments.param_pde.Kovasznay.Kovasznay_flow_param",
            "run_Kovasznay_flow",
            1e-2,
        ),
        (
            "cl_pinn.experiments.param_pde.Poisson.poisson2d_param",
            "run_Poisson2d",
            1e-3,
        ),
    ],
)
def test_five_case_acr2_entries_use_confirmed_subnetwork_defaults(
    module_name,
    function_name,
    expected_regularization,
    monkeypatch,
    tmp_path,
):
    module = importlib.import_module(module_name)
    captured = {}

    def fake_get_model(config, *args, **kwargs):
        captured.update(config)
        return SimpleNamespace()

    monkeypatch.setattr(module, "get_model", fake_get_model)
    monkeypatch.chdir(tmp_path)
    getattr(module, function_name)(
        "active_cl_replay_regularize",
        run_indices=[0],
        train=False,
        test=False,
        post_process=False,
    )

    assert captured["regularize"] == expected_regularization
    assert captured["optimizer_regularize_param"] == expected_regularization
    assert captured["optimizer_regularize_adam_only"] is False
    assert "L-BFGS branch freeze" in captured["acr2_subnetwork_policy"]


def test_schaffer_active_methods_share_default_weight_and_search_configuration():
    module = importlib.import_module(
        "cl_pinn.experiments.param_pde.continuous_function.Schaffer_param"
    )
    effective = []
    for method in (
        "active_cl",
        "active_cl_replay",
        "active_cl_replay_regularize",
    ):
        module.run_Schaffer(
            method,
            run_indices=[],
            post_process=False,
        )
        effective.append(
            {
                "bayesian_n_iter": cfg.bayesian_n_iter,
                "bayesian_kappa": cfg.bayesian_kappa,
                "bayesian_length_scale": cfg.bayesian_length_scale,
                "bayesian_proposal_mode": cfg.bayesian_proposal_mode,
                "bayesian_grid_coverage_weight": (
                    cfg.bayesian_grid_coverage_weight
                ),
                "bayesian_coverage_include_corners": (
                    cfg.bayesian_coverage_include_corners
                ),
                "loss_transform_policy": cfg.loss_transform_policy,
                "loss_weight_exponent": cfg.loss_weight_func.keywords["exponent"],
                "search_weight_exponent": (
                    cfg.active_search_func.keywords["exponent"]
                ),
                "exp_coeff": cfg.exp_coeff,
                "exp_coeff_dynamic": cfg.exp_coeff_dynamic,
                "use_pde_loss": cfg.use_pde_loss,
            }
        )

    assert effective[1:] == effective[:-1]
    assert effective[0]["loss_weight_exponent"] == 1.5
    assert effective[0]["search_weight_exponent"] == 1.5
    assert effective[0]["loss_transform_policy"] == "always"
