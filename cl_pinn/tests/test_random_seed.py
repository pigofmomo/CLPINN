import os
import random

import numpy as np
import torch
import deepxde as dde

from cl_pinn import config as cfg
from cl_pinn.experiment_config import record_runtime_config


def draw_random_values():
    return random.random(), np.random.random(), torch.rand(3)


def test_set_random_seed_covers_python_numpy_and_torch():
    cfg.set_random_seed(17)
    first = draw_random_values()
    cfg.set_random_seed(17)
    second = draw_random_values()

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])
    assert cfg.random_seed == 17
    assert cfg.bayesian_random_state == 17
    assert os.environ["PYTHONHASHSEED"] == "17"


def test_same_seed_produces_same_network_initial_state():
    cfg.set_random_seed(31)
    first = dde.nn.FNN([2, 8, 1], "tanh", "Glorot uniform")
    first_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in first.state_dict().items()
    }

    cfg.set_random_seed(31)
    second = dde.nn.FNN([2, 8, 1], "tanh", "Glorot uniform")

    assert all(
        torch.equal(first_state[name], tensor.detach().cpu())
        for name, tensor in second.state_dict().items()
    )


def test_runtime_config_records_all_seed_sources():
    cfg.set_random_seed(9)
    runtime = record_runtime_config({})
    reproducibility = runtime["reproducibility"]

    assert reproducibility["python_hash_seed"] == "9"
    assert reproducibility["python_random_seed"] == 9
    assert reproducibility["numpy_random_seed"] == 9
    assert reproducibility["torch_random_seed"] == 9
    assert reproducibility["bayesian_random_state"] == 9
    assert reproducibility["seed_sources"] == [
        "python.random",
        "numpy.random",
        "torch.cpu",
        "torch.cuda",
        "deepxde",
        "bayesian_search",
    ]
