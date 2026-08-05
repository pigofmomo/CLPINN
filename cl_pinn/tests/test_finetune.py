import copy

import numpy as np
import torch

from cl_pinn.experiment_config import reset_global_config
from cl_pinn.training import FinetuneModel
from cl_pinn.experiments.param_pde.Burgers.Burgers_param import get_model


def test_finetune_updates_only_residual_network():
    reset_global_config(18)
    np.random.seed(18)
    torch.manual_seed(18)
    base = get_model(
        {
            "num_domain": 10,
            "num_boundary": 4,
            "num_initial": 4,
            "num_params": 2,
            "layers": [4],
            "adam_iterations": 1,
            "lbfgs_iterations": 0,
        }
    )
    before = {key: value.clone() for key, value in base.net.state_dict().items()}
    model = FinetuneModel(base, [4, 3, 1])
    residual_before = [parameter.clone() for parameter in model.net.linears.parameters()]
    model.compile("adam", lr=0.001, finetune_param=np.asarray([[0.5]]))
    model.train(iterations=1, display_every=1, verbose=0)
    for key, value in base.net.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert any(
        not torch.equal(old, new)
        for old, new in zip(residual_before, model.net.linears.parameters())
    )
