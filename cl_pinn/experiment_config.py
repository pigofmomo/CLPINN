"""Helpers for keeping experiment scripts reproducible while refactoring."""

import os

import torch

from . import config as cfg


def _identity(x):
    return x


def reset_global_config(seed=None):
    """Reset mutable CL-PINN globals before configuring one experiment run."""
    # 案例脚本会原地修改 cfg 中的全局量。每次运行先重置，防止同一 Python
    # 进程连续跑多个方程/方法时继承上一次的 BO 或权重配置。
    if cfg.default_float() != "float32":
        cfg.set_default_float("float32")
    cfg.compare_bayesian = True
    cfg.bayesian_n_iter = 10
    cfg.bayesian_kappa = 10
    cfg.bayesian_length_scale = None
    # 论文实验沿用连续 GP-UCB，并将连续最优建议对齐到最近未训练网格点。
    cfg.bayesian_search_mode = "legacy_continuous"
    cfg.bayesian_random_state = None
    cfg.bayesian_proposal_mode = "best_observed"
    cfg.bayesian_diversity_strength = 0.0
    cfg.bayesian_diversity_radius = 0.1
    cfg.bayesian_grid_coverage_weight = 0.0
    cfg.bayesian_coverage_include_corners = True
    cfg.bayesian_use_observed_selected_loss = False
    cfg.replay_explore_first = False
    cfg.loss_transform_policy = "data_flag"
    cfg.fit_all = False

    # 搜索分数变换、训练参数权重和 use_pde_loss 分别重置，三者不能互相代替。
    cfg.loss_weight_func = None
    cfg.exp_coeff = 0
    cfg.exp_coeff_dynamic = 0
    cfg.use_pde_loss = False
    cfg.active_search_func = None

    cfg.search_space_tranform = _identity
    cfg.search_space_inverse_tranform = _identity

    if seed is not None:
        cfg.random_seed = seed
        cfg.set_random_seed(seed)


def record_runtime_config(config):
    """Add device metadata to an experiment config without assuming CUDA."""
    cuda_available = torch.cuda.is_available()
    config["cuda_available"] = cuda_available
    if cuda_available:
        config["cuda_device_name"] = torch.cuda.get_device_properties(0).name
    else:
        config["cuda_device_name"] = "CPU"
    # 记录“最终生效值”而不是仅记录案例传入值；这样可审计运行期覆盖后的真实口径。
    config["random_seed"] = cfg.random_seed
    config["bayesian_n_iter"] = cfg.bayesian_n_iter
    config["bayesian_kappa"] = cfg.bayesian_kappa
    config["bayesian_length_scale"] = cfg.bayesian_length_scale
    config["bayesian_search_mode"] = cfg.bayesian_search_mode
    config["bayesian_random_state"] = cfg.bayesian_random_state
    config["bayesian_proposal_mode"] = cfg.bayesian_proposal_mode
    config["bayesian_diversity_strength"] = cfg.bayesian_diversity_strength
    config["bayesian_diversity_radius"] = cfg.bayesian_diversity_radius
    config["bayesian_grid_coverage_weight"] = cfg.bayesian_grid_coverage_weight
    config["bayesian_coverage_include_corners"] = cfg.bayesian_coverage_include_corners
    config["bayesian_use_observed_selected_loss"] = cfg.bayesian_use_observed_selected_loss
    config["replay_explore_first"] = cfg.replay_explore_first
    config["loss_transform_policy"] = cfg.loss_transform_policy
    config["compare_bayesian"] = cfg.compare_bayesian
    config["fit_all"] = cfg.fit_all
    config["exp_coeff"] = cfg.exp_coeff
    config["exp_coeff_dynamic"] = cfg.exp_coeff_dynamic
    config["use_pde_loss"] = cfg.use_pde_loss
    # 同时记录两个互相独立的权重开关，便于核验同一方程不同方法是否同口径。
    config["training_parameter_weighting_enabled"] = bool(
        cfg.loss_weight_func is not None
        or cfg.exp_coeff != 0
        or cfg.exp_coeff_dynamic != 0
    )
    config["bo_search_weighting_enabled"] = cfg.active_search_func is not None
    config["loss_weight_func"] = (
        None
        if cfg.loss_weight_func is None
        else getattr(cfg.loss_weight_func, "__name__", type(cfg.loss_weight_func).__name__)
    )
    config["active_search_func"] = (
        None
        if cfg.active_search_func is None
        else getattr(
            cfg.active_search_func,
            "__name__",
            type(cfg.active_search_func).__name__,
        )
    )
    config["reproducibility"] = {
        "seed_sources": [
            "python.random",
            "numpy.random",
            "torch.cpu",
            "torch.cuda",
            "deepxde",
            "bayesian_search",
        ],
        "deepxde_default_float": cfg.default_float(),
        "torch_default_dtype": str(torch.get_default_dtype()),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "python_random_seed": cfg.random_seed,
        "numpy_random_seed": cfg.random_seed,
        "torch_random_seed": cfg.random_seed,
        "torch_cuda_random_seed": cfg.random_seed if cuda_available else None,
        "bayesian_random_state": cfg.bayesian_random_state,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
    }
    return config


def apply_weighting_switches(
    *,
    apply_training_balance=None,
    apply_search_balance=None,
    training_weight_func=None,
    search_weight_func=None,
):
    """分别控制训练参数权重和 BO 搜索加权，不改变案例的默认配置。

    两个开关为 ``None`` 时保留方法分支原有行为；显式传入 ``True``/``False``
    时，同一方程的 AC、ACR、ACR2 可以复用完全相同的配置。Poisson 当前没有
    论文既有的搜索加权函数，因此不允许把搜索加权显式开启。
    """
    switches = {
        "apply_training_balance": apply_training_balance,
        "apply_search_balance": apply_search_balance,
    }
    for name, value in switches.items():
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name} must be True, False, or None")

    if apply_training_balance is True:
        # 部分方程（Poisson）使用常数参数先验，此时函数为 None，但动态系数仍生效。
        cfg.loss_weight_func = training_weight_func
    elif apply_training_balance is False:
        cfg.loss_weight_func = None
        cfg.exp_coeff = 0
        cfg.exp_coeff_dynamic = 0

    if apply_search_balance is True:
        if search_weight_func is None:
            raise ValueError(
                "BO search weighting is unavailable because this equation "
                "has no existing search weight function"
            )
        cfg.active_search_func = search_weight_func
    elif apply_search_balance is False:
        cfg.active_search_func = None


def configure_model_from_global_config(model):
    """Bridge submitted experiment globals into the explicit model API."""
    if not hasattr(model, "configure_search"):
        return model
    # 这是旧案例脚本的可变全局配置与新 ParamModel 显式 API 之间的唯一桥接点。
    return model.configure_search(
        kappa=cfg.bayesian_kappa if cfg.bayesian_kappa is not None else 2.576,
        length_scale=(
            cfg.bayesian_length_scale
            if cfg.bayesian_length_scale is not None
            else 1.0
        ),
        mode=cfg.bayesian_search_mode,
        n_iter=cfg.bayesian_n_iter,
        transform=cfg.search_space_tranform,
        inverse_transform=cfg.search_space_inverse_tranform,
        random_state=cfg.bayesian_random_state,
        proposal_mode=cfg.bayesian_proposal_mode,
        diversity_strength=cfg.bayesian_diversity_strength,
        diversity_radius=cfg.bayesian_diversity_radius,
        grid_coverage_weight=cfg.bayesian_grid_coverage_weight,
        coverage_include_corners=cfg.bayesian_coverage_include_corners,
        use_observed_selected_loss=cfg.bayesian_use_observed_selected_loss,
        replay_explore_first=cfg.replay_explore_first,
        loss_transform=cfg.active_search_func,
        loss_transform_policy=cfg.loss_transform_policy,
        exp_coeff=cfg.exp_coeff,
        exp_coeff_dynamic=cfg.exp_coeff_dynamic,
        base_weight=cfg.loss_weight_func,
        use_pde_loss=cfg.use_pde_loss,
    )
