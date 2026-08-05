from types import SimpleNamespace
from unittest.mock import patch

from deepxde import Model, optimizers

from cl_pinn.training.iteration_configured_model import IterationConfiguredModel


class DummyOptimizer:
    def __init__(self):
        self.param_groups = [
            {
                "max_iter": 1000,
                "max_eval": 1250,
                "lr": 1,
                "line_search_fn": "strong_wolfe",
            }
        ]
        self.n_iter = 0

    def state_dict(self):
        return {"state": {0: {"n_iter": self.n_iter}}}


def bare_model(opt_name="L-BFGS"):
    model = object.__new__(IterationConfiguredModel)
    model.opt_name = opt_name
    model.opt = DummyOptimizer()
    model.train_state = SimpleNamespace(step=20)
    model.last_lbfgs_run = None
    return model


def test_lbfgs_uses_requested_iterations_and_restores_global_options():
    model = bare_model()
    original_options = dict(optimizers.LBFGS_options)
    original_group = dict(model.opt.param_groups[0])

    def fake_train(instance, *args, **kwargs):
        assert optimizers.LBFGS_options["maxiter"] == 23
        assert optimizers.LBFGS_options["iter_per_step"] == 23
        assert instance.opt.param_groups[0]["max_iter"] == 23
        assert instance.opt.param_groups[0]["line_search_fn"] is None
        instance.opt.n_iter = 23
        instance.train_state.step += 23
        return "history", instance.train_state

    with patch.object(Model, "train", fake_train):
        result = model.train(iterations=23)

    assert result[0] == "history"
    assert optimizers.LBFGS_options == original_options
    assert model.opt.param_groups[0] == original_group
    assert model.last_lbfgs_run == {
        "requested_maxiter": 23,
        "line_search_fn_effective": None,
        "completed_steps": 23,
        "optimizer_iterations": 23,
        "stopped_early": False,
    }


def test_non_lbfgs_does_not_change_lbfgs_options():
    model = bare_model(opt_name="adam")
    original_options = dict(optimizers.LBFGS_options)

    with patch.object(Model, "train", return_value=("history", model.train_state)):
        model.train(iterations=7)

    assert optimizers.LBFGS_options == original_options
    assert model.last_lbfgs_run is None


def test_lbfgs_requires_positive_integer_iterations():
    model = bare_model()
    with patch.object(Model, "train"):
        for invalid in (None, 0, -1, 2.5, True):
            try:
                model.train(iterations=invalid)
            except ValueError:
                pass
            else:
                raise AssertionError(f"invalid iterations accepted: {invalid!r}")
