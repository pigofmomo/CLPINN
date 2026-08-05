import numpy as np
import torch

from cl_pinn.data import ParamFunction
from cl_pinn.experiment_config import reset_global_config
from cl_pinn.experiments.param_pde.continuous_function.Schaffer_param import get_model


def test_schaffer_uses_migrated_param_function_and_model():
    reset_global_config(5)
    np.random.seed(5)
    torch.manual_seed(5)
    model = get_model(
        {
            "num_train": 10,
            "num_test": 5,
            "num_params": 2,
            "layers": [4],
            "adam_iterations": 1,
            "lbfgs_iterations": 0,
        }
    )
    assert type(model.data) is ParamFunction
    assert type(model).__module__ == "cl_pinn.training.param_model"
    model.compile("adam", lr=0.001)
    _, state = model.train(iterations=1, display_every=1, verbose=0)
    assert np.isfinite(state.loss_train).all()
