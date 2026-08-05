import json

import numpy as np
import torch

from cl_pinn.data.loss_weighting import DynamicLossWeighter
from cl_pinn.data.utils import np2tuple
from cl_pinn.experiment_config import reset_global_config
from cl_pinn.training import ParamModel
from cl_pinn.experiments.param_pde.Burgers.Burgers_param import get_model


def make_model(seed, *, strategy="uniform", num_params=2, layers=None):
    reset_global_config(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = {
        "num_domain": 10,
        "num_boundary": 4,
        "num_initial": 4,
        "num_params": num_params,
        "layers": layers or [8],
        "adam_iterations": 2,
        "lbfgs_iterations": 0,
    }
    model = get_model(
        config,
        param_selected_strategy=strategy,
        max_replay_num_params=4 if strategy.endswith("_replay") else None,
    )
    if strategy in {"uniform", "fixed", "fixed_random", "active_greedy"}:
        assert type(model) is ParamModel
    return model


def test_upstream_based_model_matches_plain_training_baseline():
    model = make_model(20260711)
    model.compile("adam", lr=0.001, loss_weights=[1, 1, 5])
    history, state = model.train(iterations=2, display_every=1, verbose=0)
    expected = (
        [1.3636243, 0.93557495, 3.4486184]
        if torch.cuda.is_available()
        else [1.4876561, 0.24339215, 2.1935127]
    )
    np.testing.assert_allclose(state.loss_train, expected, rtol=1e-6, atol=1e-7)
    assert history.steps == [0, 1, 2]


def test_upstream_based_model_matches_active_greedy_trajectory(tmp_path):
    model = make_model(31415, strategy="active_greedy", num_params=3, layers=[6])
    model.compile("adam", lr=0.001, loss_weights=[1, 1, 5])
    _, state = model.train(
        iterations=2, display_every=1, resample_every=1, verbose=0
    )
    expected_params = (
        [[0.01], [1.0], [0.93]]
        if torch.cuda.is_available()
        else [[0.01], [1.0], [0.61]]
    )
    expected_loss = (
        [0.008700069, 0.007354556, 1.0445056]
        if torch.cuda.is_available()
        else [0.04019595, 0.05567433, 1.294307]
    )
    np.testing.assert_allclose(model.data.x_params, expected_params, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        state.loss_train, expected_loss, rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        model.active_search_record.params_record[1],
        expected_params,
        rtol=1e-6,
        atol=1e-7,
    )
    state_record = model.active_search_record.parameter_state_record[1]
    assert state_record["source"] == "direct_runtime_snapshot"
    assert state_record["replay_parameters"] == []
    np.testing.assert_allclose(
        state_record["added_parameters"],
        [expected_params[-1]],
        rtol=1e-6,
        atol=1e-7,
    )
    recording_model = model._recording_payload()["model"]
    np.testing.assert_allclose(
        recording_model["initial_parameters"],
        expected_params[:2],
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        recording_model["current_parameters_at_last_recording"],
        expected_params,
        rtol=1e-6,
        atol=1e-7,
    )
    model.save(str(tmp_path) + "/")
    exported = json.loads(
        (tmp_path / "active_search_record.json").read_text()
    )
    assert exported["schema_version"] == 3
    assert (
        exported["steps"][0]["parameter_states"]["source"]
        == "direct_runtime_snapshot"
    )
    state_csv = (tmp_path / "parameter_state_history.csv").read_text()
    assert "state_after_step" in state_csv
    assert "new" in state_csv


def test_greedy_replay_uses_migrated_model():
    model = make_model(8, strategy="active_greedy_replay", num_params=3)
    assert type(model) is ParamModel


def test_legacy_lbfgsb_name_is_normalized_to_upstream_name():
    model = make_model(9)
    model.compile("L-BFGS-B")
    assert model.opt_name == "L-BFGS"


def test_project_metric_name_is_accepted_without_modifying_upstream_metrics():
    model = make_model(10)
    model.compile("adam", lr=0.001, metrics=["max absolute error"])
    assert len(model.metrics) == 1
    assert model.metrics[0](np.array([0.0, 2.0]), np.array([1.0, 0.0])) == 2.0


def test_multiple_metrics_are_not_duplicated():
    model = make_model(101)
    model.compile(
        "adam",
        lr=0.001,
        metrics=["l2 relative error", "max absolute error"],
    )
    assert len(model.metrics) == 2


def test_lbfgs_transition_disables_dynamic_weight_terms_and_refreshes_arrays():
    model = make_model(102, strategy="active_cl", num_params=2)
    parameters = model.data.x_params
    model.data.x_param_loss_dict = {
        np2tuple(parameters[0]): [9.0],
        np2tuple(parameters[1]): [1.0],
    }
    model.data.loss_weighter = DynamicLossWeighter(
        exp_coeff=2.0,
        exp_coeff_dynamic=-2.0,
        base_weight=lambda values: np.ones(len(values)),
    )
    model.data.set_x_param_loss_weight()
    before = dict(model.data.x_param_loss_weight_dict)

    model._prepare_lbfgs_loss_weights()

    assert model.data.loss_weighter.exp_coeff == 0.0
    assert model.data.loss_weighter.exp_coeff_dynamic == 0.0
    assert model.data.x_param_loss_weight_dict != before
    np.testing.assert_allclose(
        list(model.data.x_param_loss_weight_dict.values()), [1.0, 1.0]
    )
    assert np.isclose(model.data.x_all_loss_weight.min(), 1.0)
    assert np.isclose(model.data.x_all_loss_weight.max(), 1.0)
    transition = model._optimizer_transitions[-1]
    assert transition["transition"] == "adam_to_lbfgs"
    assert transition["exp_coeff_before"] == 2.0
    assert transition["exp_coeff_dynamic_before"] == -2.0


def test_legacy_directory_save_uses_model_prefix(tmp_path):
    model = make_model(11)
    model.compile("adam", lr=0.001)
    model.save(str(tmp_path) + "/")
    assert (tmp_path / "model-0.pt").exists()


def test_saveplot_uses_test_inputs_from_matching_best_step(tmp_path):
    model = make_model(111)
    model.compile("adam", lr=0.001, loss_weights=[1, 1, 5])
    history, state = model.train(iterations=1, display_every=1, verbose=0)
    best_shape = model._best_test_inputs.shape

    # 模拟主动训练后参数集合变化：当前测试集行数已不同，但 best_y 仍来自历史最优步。
    state.X_test = state.X_test[:1]
    if state.y_test is not None:
        state.y_test = state.y_test[:1]
    exported_state = model.saveplot(
        history, state, issave=True, isplot=False, output_dir=tmp_path
    )

    assert exported_state is not state
    assert exported_state.X_test.shape == best_shape
    metadata = json.loads((tmp_path / "best_state_export.json").read_text())
    assert metadata["used_matching_best_test_inputs"] is True
    assert metadata["best_test_input_shape"] == list(best_shape)
    assert metadata["current_test_input_shape"][0] == 1
    assert np.loadtxt(tmp_path / "test.dat").shape[0] == best_shape[0]


def test_save_persists_nonempty_active_search_record(tmp_path):
    model = make_model(13)
    model.compile("adam", lr=0.001)
    model.active_search_record.params_record[1] = [[0.1]]
    model.active_search_record.loss_record[1] = {(0.1,): 2.5}
    model.save(str(tmp_path) + "/")
    saved = tmp_path / "active_search_record-0.pt"
    assert saved.exists()
    record = torch.load(saved, weights_only=False)
    assert record.params_record[1] == [[0.1]]
    assert (tmp_path / "active_search_record.json").exists()
    assert (tmp_path / "search_steps.csv").exists()
    assert (tmp_path / "parameter_state_history.csv").exists()
    parameter_loss_path = tmp_path / "parameter_test_loss_history.csv"
    assert parameter_loss_path.exists()
    assert "2.5" in parameter_loss_path.read_text()
    exported = json.loads((tmp_path / "active_search_record.json").read_text())
    assert exported["schema_version"] == 3
    assert exported["steps"][0]["parameters"] == [[0.1]]


def test_uncompiled_model_can_restore_weights_for_legacy_inference(tmp_path):
    trained = make_model(12)
    trained.compile("adam", lr=0.001)
    saved = trained.save(str(tmp_path) + "/")
    expected = [value.detach().clone() for value in trained.net.parameters()]

    restored = make_model(99)
    restored.restore(saved)
    assert callable(restored.outputs)
    prediction = restored.predict(np.array([[0.0, 0.0, 0.1]]))
    assert prediction.shape == (1, 1)
    for actual, reference in zip(restored.net.parameters(), expected):
        torch.testing.assert_close(actual, reference)
