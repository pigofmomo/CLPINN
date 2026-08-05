import cl_pinn as dde
import cl_pinn.config as cfg
from cl_pinn import plot_results
from cl_pinn.experiment_config import (
    apply_weighting_switches,
    configure_model_from_global_config,
    record_runtime_config,
    reset_global_config,
)
from cl_pinn.experiments.reviewer_ablations.replay_sampling import configure_replay_sampling
from cl_pinn.experiments.reviewer_ablations.weight_only import configure_fixed_weight_refresh
from cl_pinn.experiments.reviewer_ablations.subnetwork import (
    configure_acr2_defaults,
    freeze_parameter_branch,
    resolve_parameter_regularization_stages,
)
from cl_pinn.experiments.reference_monitoring import (
    MONITOR_CONFIG_KEYS,
    configure_analytic_monitor,
)
from cl_pinn.visualization import plot_scalar_triptych, plot_surface_pair
import matplotlib.pyplot as plt
import torch
import numpy as np
import os
import json
from functools import partial


# define the parameterized Schaffer function
# a: [0.001, 1]
def Schaffer_param(X):
    x1, x2, a = X[:, 0:1], X[:, 1:2], X[:, 2:3]
    x = np.square(x1) + np.square(x2)
    y = (np.sin(x) - 0.5) / np.square(1 + a * x)
    return y


def input_transform(range):
    def input_norm(X):
        X_norm = X.clone()
        X_norm[:, 0] = X[:, 0] / range[0]
        X_norm[:, 1] = X[:, 1] / range[1]
        X_norm[:, 2] = X[:, 2] / range[2]
        return X_norm

    return input_norm


def get_model(
    config,
    x_params_fixed=None,
    param_selected_strategy="uniform",
    max_replay_num_params=None,
):

    x_range = 5
    param_range = 1
    geom = dde.geometry.Rectangle((-x_range, -x_range), (x_range, x_range))
    paramdomain = dde.geometry.Parameter1D(0.001, 1.0)
    param_grid_points = np.hstack(
        (
            np.linspace(0.001, 0.009, 9),
            np.linspace(0.01, 0.09, 9),
            np.linspace(0.1, 1, 10),
        )
    )[:, np.newaxis].astype(cfg.real(np))
    paramdomain.set_grid_points(np.around(param_grid_points, decimals=4))

    num_train = config["num_train"]
    num_test = config["num_test"]
    num_params = config["num_params"]

    data = dde.data.ParamFunction(
        geom,
        paramdomain,
        Schaffer_param,
        num_train,
        num_test,
        num_params,
        train_distribution="uniform",
        x_params_fixed=x_params_fixed,
        param_select_strategy=param_selected_strategy,
        max_replay_num_params=max_replay_num_params,
    )
    configure_replay_sampling(data, config.get("replay_sample_mode", "legacy_sparse"))

    if "regularize" in config and config["regularize"]:
        net = dde.nn.ParamFNN(
            config["layers"], "sin", "Glorot normal", dtype=torch.float32
        )
    else:
        net = dde.nn.FNN(
            [3] + config["layers"] + [1],
            "sin",
            "Glorot normal",
            dtype=torch.float32,
        )

    input_norm = input_transform([x_range, x_range, param_range])
    net.apply_feature_transform(input_norm)

    model = dde.ParamModel(data, net)
    configure_model_from_global_config(model)

    return model


def train_model(config, model, save_path, resample_every=None, regularize_param=None):
    if regularize_param is None:
        regularize_param = config.get("optimizer_regularize_param")
    adam_regularize_param, lbfgs_regularize_param = (
        resolve_parameter_regularization_stages(
            regularize_param,
            adam_only=config.get("optimizer_regularize_adam_only", False),
        )
    )
    config["optimizer_regularize_param_adam_effective"] = adam_regularize_param
    config["optimizer_regularize_param_lbfgs_effective"] = lbfgs_regularize_param
    config["parameter_branch_adam_decay_enabled"] = bool(adam_regularize_param)
    config["parameter_branch_lbfgs_frozen_effective"] = bool(
        lbfgs_regularize_param
    ) or bool(config.get("freeze_parameter_branch_lbfgs", False))
    model.configure_recording(save_path, config)
    monitor_axis = np.arange(-5, 5, 0.1, dtype=cfg.real(np))
    monitor_x1, monitor_x2 = np.meshgrid(monitor_axis, monitor_axis)
    configure_analytic_monitor(
        config,
        model,
        save_path,
        parameter_grid=model.data.paramdomain.grid_points,
        parameter_names=("a",),
        spatial_inputs=np.column_stack((monitor_x1.ravel(), monitor_x2.ravel())),
        truth_function=Schaffer_param,
        output_names=("solution",),
        source="Schaffer_param analytic expression",
    )
    if "resample_every" in config:
        resample_every = config["resample_every"]

    model.compile(
        "adam",
        lr=0.001,
        metrics=["l2 relative error", "MAPE", "max absolute error"],
        regularize_param=adam_regularize_param,
    )
    losshistory, train_state = model.train(
        iterations=config["adam_iterations"], resample_every=resample_every
    )
    train_time_adam = model.get_time_cost()

    if config.get("freeze_parameter_branch_lbfgs", False):
        config["frozen_parameter_branch_numel"] = freeze_parameter_branch(model.net)

    model.compile(
        "L-BFGS",
        metrics=["l2 relative error", "MAPE", "max absolute error"],
        regularize_param=lbfgs_regularize_param,
    )
    losshistory, train_state = model.train(
        iterations=config["lbfgs_iterations"], resample_every=resample_every
    )
    train_time_lbfgs = model.get_time_cost()

    if not os.path.exists(save_path):
        os.mkdir(save_path)
    model.save(save_path)

    config["train_time_adam"] = train_time_adam
    config["train_time_lbfgs"] = train_time_lbfgs

    record_runtime_config(config)

    config["random_seed"] = cfg.random_seed

    model.saveplot(
        losshistory, train_state, issave=True, isplot=False, output_dir=save_path
    )
    dde.utils.saveconfig(config, save_path)


def test_model(config, model_dir, model_file_name=None, plot=False):
    if model_file_name:
        model_path = model_dir + model_file_name
    else:
        files = os.listdir(model_dir)
        model_file_names = [item for item in files if item.startswith("model")]
        if len(model_file_names) > 0:
            model_file_names.sort(reverse=True)
            model_file_name = model_file_names[0]
            model_path = model_dir + model_file_name
        else:
            raise Exception("No model file found!")

    model = get_model(config)
    model.restore(model_path)

    params = model.data.paramdomain.grid_points
    params_visual = np.array(
        [0.001, 0.01, 0.1, 0.5, 0.8, 1.0], dtype=cfg.real(np)
    )

    metric_list = ["mse", "l2 relative error", "max absolute error"]
    test_errors = []
    for i in range(params.shape[0]):
        param = params[i, :]

        errors, Y_pred_grid, Y_true_grid = evaluate_param(model, param, metric_list)
        test_errors.append(errors)

        # 网格为 float32，不能用 Python list 的精确相等判断代表参数。
        if plot and np.any(np.isclose(float(param[0]), params_visual, rtol=0, atol=5e-7)):
            plot_param(Y_pred_grid, Y_true_grid, model_dir, param)

    test_errors = np.array(test_errors)
    mean_errors = np.hstack((np.nan, np.mean(test_errors[:, 1:], axis=0)))
    test_errors = np.vstack((test_errors, mean_errors)).tolist()
    np.savetxt(
        model_dir + "/test_errors.txt",
        test_errors,
        header="param " + " ".join(metric_list),
    )
    if plot:
        plt.show()


def evaluate_param(model, param, metric_list):
    x_range = 5
    X1 = np.arange(-x_range, x_range, 0.1, dtype=cfg.real(np))
    X2 = np.arange(-x_range, x_range, 0.1, dtype=cfg.real(np))
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    X = np.vstack((np.ravel(X1_grid), np.ravel(X2_grid))).T

    Param = np.full((X.shape[0], 1), float(param[0]), dtype=cfg.real(np))
    X_corrds_with_param = np.hstack((X, Param)).astype(cfg.real(np), copy=False)
    Y_true = Schaffer_param(X_corrds_with_param)
    Y_true_grid = Y_true.reshape(X1_grid.shape)
    Y_pred = model.predict(X_corrds_with_param)
    Y_pred_grid = Y_pred.reshape(X1_grid.shape)

    errors = []
    for metric in metric_list:
        metric_fn = dde.metrics.get(metric)
        errors.append(metric_fn(Y_true_grid, Y_pred_grid).astype(float))

    print(f"Schaffer param: {param}" + "   Errors: ", errors)
    errors = param.tolist() + errors

    return errors, Y_pred_grid, Y_true_grid


def plot_param(Y_pred_grid, Y_true_grid, model_dir, param, pic_tile=""):
    x_range = 5
    X1 = np.arange(-x_range, x_range, 0.1)
    X2 = np.arange(-x_range, x_range, 0.1)
    X1_grid, X2_grid = np.meshgrid(X1, X2)

    plot_surface_pair(
        X1_grid,
        X2_grid,
        Y_pred_grid,
        Y_true_grid,
        output_path=model_dir + pic_tile + f"Schaffer_param_{float(param[0]):.2e}",
        figure_title=rf"Schaffer function ($a={float(param[0]):.3g}$)",
    )
    plot_scalar_triptych(
        Y_pred_grid,
        Y_true_grid,
        extent=(-x_range, x_range, -x_range, x_range),
        output_path=model_dir
        + pic_tile
        + f"Schaffer_param_{float(param[0]):.2e}_comparison",
        figure_title=rf"Schaffer function ($a={float(param[0]):.3g}$)",
        x_label=r"$x_1$",
        y_label=r"$x_2$",
    )


# a [0.001, 1], log10(a) + 3 [0, 2]


def balance_func(x, exponent=2.0):
    return np.exp((np.log10(x) + 3) * exponent)


def Scaffer_loss_weight(x_params, exponent=2.0):
    loss_weight = np.ones(x_params.shape[0], dtype=cfg.real(np))
    loss_weight = loss_weight * balance_func(x_params[:, 0], exponent=exponent)
    # loss_weight = loss_weight * np.exp( (np.log10(x_params[:, 0]) + 3) * 2) # 0.001-1
    return loss_weight


# 加权后的loss会趋于相等，那么比较加后的loss。这里的loss是test loss，就是没有add weight的
def Scaffer_active_search_func(loss, param, exponent=2.0):
    loss_transformed = balance_func(float(param[0]), exponent=exponent) * loss
    # loss_transformed = np.exp( (np.log10(float(param[0])) + 3) * 2) * loss
    return loss_transformed.astype(float)


def Scaffer_search_space_transform(x):
    y = x.copy()
    if len(x.shape) == 1:
        y[0] = np.log10(x[0])
    else:
        y[:, 0] = np.log10(x[:, 0])
    return y


def Scaffer_search_space_inverse_transform(x):
    y = x.copy()
    if len(x.shape) == 1:
        y[0] = 10 ** x[0]
    else:
        y[:, 0] = 10 ** x[:, 0]
    return y


SCHAFFER_SHARED_BALANCE_EXPONENT = 1.5


def configure_schaffer_active_defaults():
    """统一 Schaffer 的 AC/ACR/ACR2 共享权重与 BO 配置。

    三种方法只应在 replay 和 ACR2 参数子网络机制上递进；训练参数权重、
    搜索分数权重、启用时机以及 BO/coverage 超参数都从这里设置，避免调参时
    只修改某一个方法而形成混杂比较。
    """
    exponent = SCHAFFER_SHARED_BALANCE_EXPONENT
    cfg.bayesian_n_iter = 10
    cfg.bayesian_kappa = 5
    cfg.bayesian_length_scale = 0.5
    cfg.bayesian_proposal_mode = "final_ucb"
    cfg.bayesian_grid_coverage_weight = 0.7
    cfg.bayesian_coverage_include_corners = False
    # ParamFunction 没有 replay 阶段的 data flag 切换，因此显式从首次搜索起启用。
    cfg.loss_transform_policy = "always"
    cfg.loss_weight_func = partial(Scaffer_loss_weight, exponent=exponent)
    cfg.active_search_func = partial(
        Scaffer_active_search_func,
        exponent=exponent,
    )
    cfg.exp_coeff = 2
    cfg.exp_coeff_dynamic = -2
    cfg.search_space_tranform = Scaffer_search_space_transform
    cfg.search_space_inverse_tranform = Scaffer_search_space_inverse_transform
    return exponent


# 11 methods:
# uniform, fixed, fixed_random
# active_greedy, active_greedy_replay, active_greedy_regularize, active_greedy_replay_regularize
# active_cl, active_cl_replay, active_cl_regularize, active_cl_replay_regularize
def run_Schaffer(
    method,
    times=1,
    train=False,
    test=True,
    post_process=True,
    resume=False,
    run_indices=None,
    search_mode=None,
    bayesian_random_state=None,
    config_overrides=None,
    search_overrides=None,
    max_replay_num_params_override=None,
):
    reset_global_config()
    if search_mode is not None:
        cfg.bayesian_search_mode = search_mode
    if bayesian_random_state is not None:
        cfg.bayesian_random_state = bayesian_random_state

    config = {
        "num_train": 2500,
        "num_test": 1000,
        "num_params": 15,
        "layers": [30] * 4,
        "adam_iterations": 20000,
        "lbfgs_iterations": 20000,
    }

    x_params_fixed = None
    max_replay_num_params = None
    balance_exponent_default = 2.0
    reviewer_weight_only = False
    if method == "uniform":
        model_dir = "./multi_params/uniform/"
        param_select_strategy = "uniform"
        random_seeds = [0, 1, 2]
    elif method == "fixed":
        model_dir = "./multi_params/fixed/"
        param_select_strategy = "fixed"
        x_params_fixed = np.array(
            [
                0.001,
                0.003,
                0.005,
                0.007,
                0.009,
                0.01,
                0.03,
                0.05,
                0.07,
                0.09,
                0.1,
                0.3,
                0.5,
                0.7,
                1.0,
            ],
            dtype=np.float32,
        )[:, np.newaxis]
        random_seeds = [0, 1, 2]
    # elif method == "fixed_random":
    #     model_dir = "./multi_params/fixed_random/"
    #     param_select_strategy = "fixed_random"
    #     x_params_fixed = np.array([0.001, 0.01, 0.1, 1.0])[:, np.newaxis]

    elif method == "active_greedy":
        model_dir = "./multi_params/active_greedy/"
        param_select_strategy = "active_greedy"
        config["resample_every"] = 1000
        random_seeds = [0, 1, 2]
    # elif method == "active_greedy_replay":
    #     model_dir = "./multi_params/active_greedy_replay/"
    #     param_select_strategy = "active_greedy_replay"
    #     config["resample_every"] = 500
    #     max_replay_num_params = 30
    # elif method == "active_greedy_regularize":
    #     model_dir = "./multi_params/active_greedy_regularize/"
    #     param_select_strategy = "active_greedy"
    #     config["resample_every"] = 1000
    #     config["layers"] = [[[2, 30], [1, 30]], 30, 30, 30, 1]
    #     config["regularize"] = 0.001
    # elif method == "active_greedy_replay_regularize":
    #     model_dir = "./multi_params/active_greedy_replay_regularize/"
    #     param_select_strategy = "active_greedy_replay"
    #     config["resample_every"] = 500
    #     max_replay_num_params = 30
    #     config["layers"] = [[[2, 30], [1, 30]], 30, 30, 30, 1]
    #     config["regularize"] = 0.001

    elif method == "active_cl":
        balance_exponent_default = configure_schaffer_active_defaults()
        model_dir = "./multi_params/active_cl/"
        param_select_strategy = "active_cl"
        config["resample_every"] = 1000
        random_seeds = [0, 1, 2]
    elif method == "active_cl_replay":
        balance_exponent_default = configure_schaffer_active_defaults()
        model_dir = "./multi_params/active_cl_replay/"
        param_select_strategy = "active_cl_replay"
        config["resample_every"] = 500
        max_replay_num_params = 30
        random_seeds = [0, 1, 2]
    elif method == "fixed_weighted":
        # Reviewer-only half of the 2x2 BO/weighting ablation.  It uses the
        # exact FIX parameter set from the beginning and periodically refreshes
        # Eq. (4) weights, but it never adds a BO-selected parameter.
        model_dir = "./multi_params/fixed_weighted/"
        param_select_strategy = "fixed"
        x_params_fixed = np.array(
            [
                0.001, 0.003, 0.005, 0.007, 0.009,
                0.01, 0.03, 0.05, 0.07, 0.09,
                0.1, 0.3, 0.5, 0.7, 1.0,
            ],
            dtype=np.float32,
        )[:, np.newaxis]
        config["resample_every"] = 1000
        config["reviewer_ablation"] = "weight_only_fixed_set"
        reviewer_weight_only = True
        balance_exponent_default = 1.5
        cfg.loss_weight_func = partial(
            Scaffer_loss_weight, exponent=balance_exponent_default
        )
        cfg.active_search_func = partial(
            Scaffer_active_search_func, exponent=balance_exponent_default
        )
        cfg.exp_coeff = 2
        cfg.exp_coeff_dynamic = -2
        random_seeds = [0, 1, 2]
    # elif method == "active_cl_regularize":
    #     model_dir = "./multi_params/active_cl_regularize/"
    #     param_select_strategy = "active_cl"
    #     config["resample_every"] = 1000
    #     config["layers"] = [[[2, 30], [1, 30]], 30, 30, 30, 1]
    #     config["regularize"] = 0.001
    elif method == "active_cl_replay_regularize":
        balance_exponent_default = configure_schaffer_active_defaults()
        model_dir = "./multi_params/active_cl_replay_regularize/"
        param_select_strategy = "active_cl_replay"
        config["resample_every"] = 500
        max_replay_num_params = 30
        config["layers"] = [[[2, 30], [1, 30]], 30, 30, 30, 1]
        configure_acr2_defaults(config, 0.01)
        random_seeds = [0, 1, 2]
    else:
        raise ValueError("method not found")

    # 调参实验只通过显式覆盖项改变预算或采样周期，默认论文复现配置保持不变。
    # 覆盖项会随 config.json 一起保存，确保每次试验均可审计和复跑。
    if config_overrides:
        allowed_overrides = {
            "num_train",
            "num_test",
            "num_params",
            "layers",
            "adam_iterations",
            "lbfgs_iterations",
            "resample_every",
            "regularize",
            "optimizer_regularize_param",
            "optimizer_regularize_adam_only",
            "replay_sample_mode",
            "freeze_parameter_branch_lbfgs",
        } | MONITOR_CONFIG_KEYS
        unknown = set(config_overrides) - allowed_overrides
        if unknown:
            raise ValueError(f"Unsupported Schaffer config overrides: {sorted(unknown)}")
        config.update(config_overrides)
    if max_replay_num_params_override is not None:
        max_replay_num_params = int(max_replay_num_params_override)

    # Bayesian/权重调参必须显式传入；不传时完全保留论文复现配置。
    # balance_exponent 同时控制训练基础权重，并在启用搜索加权时控制搜索目标尺度。
    if search_overrides:
        if not (param_select_strategy.startswith("active_cl") or reviewer_weight_only):
            raise ValueError("Schaffer search overrides only support active_cl methods")
        allowed_search_overrides = {
            "bayesian_kappa",
            "bayesian_length_scale",
            "bayesian_n_iter",
            "bayesian_proposal_mode",
            "bayesian_diversity_strength",
            "bayesian_diversity_radius",
            "bayesian_grid_coverage_weight",
            "coverage_include_corners",
            "loss_transform_policy",
            "exp_coeff",
            "exp_coeff_dynamic",
            "balance_exponent",
            "apply_training_balance",
            "apply_search_balance",
            "use_pde_loss",
        }
        unknown = set(search_overrides) - allowed_search_overrides
        if unknown:
            raise ValueError(
                f"Unsupported Schaffer search overrides: {sorted(unknown)}"
            )
        if "bayesian_kappa" in search_overrides:
            cfg.bayesian_kappa = float(search_overrides["bayesian_kappa"])
        if "bayesian_length_scale" in search_overrides:
            cfg.bayesian_length_scale = float(
                search_overrides["bayesian_length_scale"]
            )
        if "bayesian_n_iter" in search_overrides:
            cfg.bayesian_n_iter = int(search_overrides["bayesian_n_iter"])
        if "bayesian_proposal_mode" in search_overrides:
            cfg.bayesian_proposal_mode = str(
                search_overrides["bayesian_proposal_mode"]
            )
        if "bayesian_diversity_strength" in search_overrides:
            cfg.bayesian_diversity_strength = float(
                search_overrides["bayesian_diversity_strength"]
            )
        if "bayesian_diversity_radius" in search_overrides:
            cfg.bayesian_diversity_radius = float(
                search_overrides["bayesian_diversity_radius"]
            )
        if "bayesian_grid_coverage_weight" in search_overrides:
            cfg.bayesian_grid_coverage_weight = float(
                search_overrides["bayesian_grid_coverage_weight"]
            )
        if "coverage_include_corners" in search_overrides:
            cfg.bayesian_coverage_include_corners = bool(
                search_overrides["coverage_include_corners"]
            )
        if "loss_transform_policy" in search_overrides:
            cfg.loss_transform_policy = str(
                search_overrides["loss_transform_policy"]
            )
        if "exp_coeff" in search_overrides:
            cfg.exp_coeff = float(search_overrides["exp_coeff"])
        if "exp_coeff_dynamic" in search_overrides:
            cfg.exp_coeff_dynamic = float(search_overrides["exp_coeff_dynamic"])
        if "use_pde_loss" in search_overrides:
            cfg.use_pde_loss = bool(search_overrides["use_pde_loss"])

        balance_exponent = float(search_overrides.get("balance_exponent", balance_exponent_default))
        training_weight_func = partial(
            Scaffer_loss_weight, exponent=balance_exponent
        )
        cfg.loss_weight_func = training_weight_func
        search_weight_func = partial(
            Scaffer_active_search_func, exponent=balance_exponent
        )
        apply_search_balance = search_overrides.get("apply_search_balance")
        if apply_search_balance is None and cfg.active_search_func is not None:
            cfg.active_search_func = search_weight_func
        apply_weighting_switches(
            apply_training_balance=search_overrides.get(
                "apply_training_balance"
            ),
            apply_search_balance=apply_search_balance,
            training_weight_func=training_weight_func,
            search_weight_func=search_weight_func,
        )
        config["search_tuning"] = dict(search_overrides)

    selected_runs = range(times) if run_indices is None else run_indices
    for i in selected_runs:
        if random_seeds is not None:
            if random_seeds[i] is None:
                continue
            cfg.random_seed = random_seeds[i]
            cfg.set_random_seed(cfg.random_seed)

        print(f"Start training Schaffer, method:{method}")
        print("run: ", i, " random seed: ", cfg.random_seed)

        model = get_model(
            config,
            x_params_fixed=x_params_fixed,
            param_selected_strategy=param_select_strategy,
            max_replay_num_params=max_replay_num_params,
        )
        if reviewer_weight_only:
            configure_fixed_weight_refresh(model)
        model_dir_run = model_dir + f"run_{i}_seed_{cfg.random_seed}/"
        if not os.path.exists(model_dir_run):
            os.makedirs(model_dir_run)
        model_files = [
            item for item in os.listdir(model_dir_run) if item.startswith("model")
        ]
        if train and not (resume and model_files):
            train_model(config, model, save_path=model_dir_run)
            model_files = [
                item for item in os.listdir(model_dir_run) if item.startswith("model")
            ]
        if test and not (resume and os.path.exists(model_dir_run + "test_errors.txt")):
            test_model(config, model_dir_run, plot=True)

    if post_process:
        summarize_result = {}
        train_time_adam_list = []
        train_time_lbfgs_list = []
        test_errors_list = []
        dir_list = os.listdir(model_dir)
        dir_list.sort()
        for dir_name in dir_list:
            if dir_name.startswith("run"):
                with open(model_dir + dir_name + "/config.json", "r") as f:
                    config_json = json.load(f)
                train_time_adam_list.append(config_json["train_time_adam"])
                train_time_lbfgs_list.append(config_json["train_time_lbfgs"])
                test_errors = np.loadtxt(model_dir + dir_name + "/test_errors.txt")
                test_errors_list.append(test_errors[-1, 1:])
        test_errors_list = np.vstack(test_errors_list)
        summarize_result["train_time_adam"] = [
            np.mean(train_time_adam_list).astype(float),
            np.std(train_time_adam_list).astype(float),
        ]
        summarize_result["train_time_lbfgs"] = [
            np.mean(train_time_lbfgs_list).astype(float),
            np.std(train_time_lbfgs_list).astype(float),
        ]
        summarize_result["test_error"] = [
            np.mean(test_errors_list, axis=0).tolist(),
            np.std(test_errors_list, axis=0).tolist(),
        ]
        with open(model_dir + "summarize_result.json", "w") as f:
            json.dump(summarize_result, f, indent=4, sort_keys=True)
        print("method: ", method, " summarize_result: ", summarize_result)


def result_to_table():
    method_list = [
        "uniform",
        "fixed",
        "active_greedy",
        "active_cl",
        "active_cl_replay",
        "active_cl_replay_regularize",
    ]

    result_txt = "method & mse & l2 rel & time \n"
    for method in method_list:
        model_dir = f"./multi_params/{method}/"
        with open(model_dir + "summarize_result.json", "r") as f:
            summarize_result = json.load(f)

        time = (
            "{:.3e}".format(summarize_result["train_time_adam"][0])
            + "+"
            + "{:.3e}".format(summarize_result["train_time_lbfgs"][0])
        )
        mse = (
            "{:.3e}".format(summarize_result["test_error"][0][0])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][0])
            + ")"
        )
        l2_rel = (
            "{:.3e}".format(summarize_result["test_error"][0][1])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][1])
            + ")"
        )
        result_txt += f"{method}   &   {mse}   &   {l2_rel}   &   {time} \n"

    print(result_txt)
    with open("./multi_params/result.txt", "w") as f:
        f.write(result_txt)

    result_latex = "& Method & MSE($\\times10^{-4}$) & L2-rel($\\times10^{-2}$) \n"
    for method in method_list:
        model_dir = f"./multi_params/{method}/"
        with open(model_dir + "summarize_result.json", "r") as f:
            summarize_result = json.load(f)

        mse = (
            "{:.3f}".format(summarize_result["test_error"][0][0] / 1e-4)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][0] / 1e-4)
        )
        l2_rel = (
            "{:.3f}".format(summarize_result["test_error"][0][1] / 1e-2)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][1] / 1e-2)
        )
        result_latex += f"&   {method}   &   ${mse}$   &   ${l2_rel}$  \n"

    print(result_latex)
    with open("./multi_params/result_latex.txt", "w") as f:
        f.write(result_latex)


def plot_error_distribution():
    # "active_cl_replay_regularize"
    model_dir = os.getcwd() + f"/multi_params/active_cl_replay/run_0_seed_3/"
    loss_file = model_dir + "/test_errors.txt"
    save_file = model_dir
    param_name = "$a$"
    metrics = [[1, "MSE"], [2, "L2 relative error"]]
    plot_results.plot_error_distribution1d(
        loss_file, save_file, param_name, metrics, x_log=True, y_log=True
    )


def plot_loss_curve():
    method = "active_cl_replay_regularize"
    model_dir = os.getcwd() + f"/multi_params/{method}/"
    dir_list = os.listdir(model_dir)
    dir_list.sort()
    for dir_name in dir_list:
        if dir_name.startswith("run"):
            loss_file = model_dir + dir_name + "/loss.dat"
            save_file = model_dir + dir_name + "/loss_curve.png"
            legend = ["Train loss"]
            plot_results.plot_loss_curve(loss_file, save_file, legend)


if __name__ == "__main__":

    device = torch.device("cuda:1")
    torch.cuda.set_device(device)

    # method = "fixed"
    # times = 3
    # train = True
    # test = True
    # post_process = False
    # run_Schaffer(method, times, train, test, post_process)

    # ac 不太好是因为分布在小的点上，满了，所以没法继续探索。但是Loss 均衡还是起到了一定的作用

    for method in [ 
                #    "uniform", "fixed",
                #     "active_greedy",
                    "active_cl",
                    # "active_cl_replay",
                    # "active_cl_replay_regularize"
                    ]:
        times = 3
        train = True
        test = True
        post_process = True
        run_Schaffer(method, times, train, test, post_process)
    #
    # result_to_table()

    # plot_error_distribution()

    # plot_loss_curve()
    # record = torch.load("./multi_params/active_greedy/run_0_seed_0/active_search_record-2024-08-12-03-15.pt")

    pass
