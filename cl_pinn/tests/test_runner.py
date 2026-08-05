import argparse
import json

import numpy as np
import pytest

from cl_pinn.experiments import reproduce_legacy
from cl_pinn.runner import build_smoke_config, run_experiment


def test_safe_runner_writes_config_and_metrics(tmp_path):
    output = tmp_path / "run"
    config = build_smoke_config("burgers", "uniform", 9, output)
    metrics = run_experiment(config)
    assert metrics["steps"] == [0, 2]
    assert metrics["train_shape"] == [662, 3]
    assert json.loads((output / "config.json").read_text())["seed"] == 9
    np.testing.assert_allclose(
        json.loads((output / "metrics.json").read_text())["parameters"],
        [[0.01], [1.0]],
        rtol=0,
        atol=1e-7,
    )


def test_reproduction_metadata_resolves_consolidated_layout(tmp_path):
    from cl_pinn.experiments.param_pde.Burgers import Burgers_param

    metadata = reproduce_legacy._metadata(
        "burgers", "uniform", 1, Burgers_param, tmp_path
    )

    assert metadata["deepxde_model_sha256"]
    assert set(metadata["code_sha256"]) == {
        "case_entry",
        "training_controller",
        "iteration_configured_model",
        "discrete_search",
        "legacy_search",
        "experiment_config",
        "reviewer_replay_sampling",
        "reviewer_weight_only",
        "reviewer_subnetwork",
        "deepxde_model",
    }


def test_layers_json_parses_capacity_override():
    assert reproduce_legacy._parse_layers_json("[34, 34, 34, 34]") == [34] * 4


def test_layers_json_rejects_non_list():
    with pytest.raises(argparse.ArgumentTypeError):
        reproduce_legacy._parse_layers_json("34")


def test_burgers_search_transform_override_is_explicit_and_reversible():
    import cl_pinn.config as global_config
    from cl_pinn.experiments.param_pde.Burgers import Burgers_param

    old_transform = global_config.search_space_tranform
    old_inverse = global_config.search_space_inverse_tranform
    try:
        Burgers_param._configure_search_space_transform("none")
        assert global_config.search_space_tranform is None
        assert global_config.search_space_inverse_tranform is None

        Burgers_param._configure_search_space_transform("log10")
        assert global_config.search_space_tranform is Burgers_param.Burgers_search_space_transform
        assert (
            global_config.search_space_inverse_tranform
            is Burgers_param.Burgers_search_space_inverse_transform
        )

        with pytest.raises(ValueError, match="Unsupported Burgers search transform"):
            Burgers_param._configure_search_space_transform("bad")
    finally:
        global_config.search_space_tranform = old_transform
        global_config.search_space_inverse_tranform = old_inverse
