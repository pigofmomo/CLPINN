"""CL-PINN configuration and compatibility names used by paper scripts."""

import os
import random

import numpy as np
import torch

from deepxde import config as _dde_config

real = _dde_config.real
default_float = _dde_config.default_float

# 这里保存的是所有案例共用的“起始状态”，不是每个方程不可修改的最终配置。
# 各案例会在 reset_global_config() 之后按方程和方法覆盖这些值；正式运行时再把
# 最终生效值写入 recording_config.json，避免只看本文件误判实验口径。
random_seed = None
compare_bayesian = True
bayesian_n_iter = 10
bayesian_kappa = 10
bayesian_length_scale = None
bayesian_search_mode = "legacy_continuous"
bayesian_random_state = None
fit_all = False

# 以下三个量控制论文 Eq. (4) 一类的训练逐参数权重：
# base loss_weight_func 给出参数先验，两个 exp 系数分别调节当前 loss 和下降速率。
loss_weight_func = None
exp_coeff = 0
exp_coeff_dynamic = 0

# use_pde_loss 只切换“搜索时如何评价参数难度”，不控制训练权重作用于哪些 loss 项。
use_pde_loss = False

# active_search_func 是 BO/贪婪比较分数的可选尺度变换；它与训练 loss_weight_func
# 是两个独立入口，案例若希望二者同尺度，需要显式同时配置。
active_search_func = None
search_space_tranform = lambda values: values
search_space_inverse_tranform = lambda values: values


def set_default_float(value):
    return _dde_config.set_default_float(value)


def set_random_seed(seed):
    """Seed every RNG used by the PyTorch experiments deterministically.

    ``PYTHONHASHSEED`` only affects Python hash randomization when it is set
    before interpreter startup; assigning it here also propagates the selected
    seed to child processes and records the intended value.
    """
    global random_seed, bayesian_random_state
    seed = int(seed)
    # Python、NumPy、PyTorch、CUDA、DeepXDE 和 BO 共用同一 seed，确保一次运行的
    # 参数选择轨迹与网络初始化可以一起复现。
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # 确定性算法可能牺牲少量速度，但正式三 seed 结果优先保证可追溯性。
    torch.use_deterministic_algorithms(True)
    _dde_config.set_random_seed(seed)
    random_seed = seed
    bayesian_random_state = seed
