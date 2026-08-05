import os
import random

import numpy as np
import torch
from .real import Real

# Default float type
real = Real(64)
# real = Real(32)
# Random seed
random_seed = None

# 主要有alpha(控制噪声），kappa(探索和寻优平衡)，总次数，Matern核的尺度和nu
compare_bayesian = True
bayesian_n_iter = 10
bayesian_kappa = 10
bayesian_length_scale = None
fit_all = False


loss_weight_func = None
exp_coeff = 0
exp_coeff_dynamic = 0
use_pde_loss = False
active_search_func = None

search_space_tranform = lambda x: x
search_space_inverse_tranform = lambda x: x

def default_float():
    """Returns the default float type, as a string."""
    if real.precision == 64:
        return "float64"
    elif real.precision == 32:
        return "float32"
    elif real.precision == 16:
        return "float16"


def set_default_float(value):
    """Sets the default float type.

    The default floating point type is 'float32'.

    Args:
        value (String): 'float16', 'float32', or 'float64'.
    """
    if value == "float16":
        print("Set the default float type to float16")
        real.set_float16()
    elif value == "float32":
        print("Set the default float type to float32")
        real.set_float32()
    elif value == "float64":
        print("Set the default float type to float64")
        real.set_float64()
    else:
        raise ValueError(f"{value} not supported in deepXDE")

    torch.set_default_dtype(real(torch))


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    global random_seed
    random_seed = seed

