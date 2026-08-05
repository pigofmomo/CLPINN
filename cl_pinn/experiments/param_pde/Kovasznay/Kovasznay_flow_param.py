import cl_pinn as dde
import cl_pinn.config as cfg
from cl_pinn import plot_results
from cl_pinn.experiment_config import (
    apply_weighting_switches,
    configure_model_from_global_config,
    record_runtime_config,
    reset_global_config,
)
from cl_pinn.experiments.reviewer_ablations.replay_sampling import (
    configure_replay_sampling,
)
from cl_pinn.experiments.reviewer_ablations.subnetwork import (
    configure_acr2_defaults,
    freeze_parameter_branch,
    resolve_parameter_regularization_stages,
)
from cl_pinn.experiments.reviewer_ablations.weight_only import (
    configure_fixed_weight_refresh,
)
from cl_pinn.experiments.reference_monitoring import (
    MONITOR_CONFIG_KEYS,
    configure_analytic_monitor,
)
from cl_pinn.visualization import plot_field_comparison_grid
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import json
from functools import partial


def pde(x, u):
    Re = x[:, 2:3]
    u_vel, v_vel, p = u[:, 0:1], u[:, 1:2], u[:, 2:]
    u_vel_x = dde.grad.jacobian(u, x, i=0, j=0)
    u_vel_y = dde.grad.jacobian(u, x, i=0, j=1)
    u_vel_xx = dde.grad.hessian(u, x, component=0, i=0, j=0)
    u_vel_yy = dde.grad.hessian(u, x, component=0, i=1, j=1)

    v_vel_x = dde.grad.jacobian(u, x, i=1, j=0)
    v_vel_y = dde.grad.jacobian(u, x, i=1, j=1)
    v_vel_xx = dde.grad.hessian(u, x, component=1, i=0, j=0)
    v_vel_yy = dde.grad.hessian(u, x, component=1, i=1, j=1)

    p_x = dde.grad.jacobian(u, x, i=2, j=0)
    p_y = dde.grad.jacobian(u, x, i=2, j=1)

    momentum_x = (
        u_vel * u_vel_x + v_vel * u_vel_y + p_x - 1 / Re * (u_vel_xx + u_vel_yy)
    )
    momentum_y = (
        u_vel * v_vel_x + v_vel * v_vel_y + p_y - 1 / Re * (v_vel_xx + v_vel_yy)
    )
    continuity = u_vel_x + v_vel_y

    return [momentum_x, momentum_y, continuity]


def u_sol(x):
    Re = x[:, 2:3]
    nu = 1 / Re
    l = 1 / (2 * nu) - np.sqrt(1 / (4 * nu**2) + 4 * np.pi**2)
    return 1 - np.exp(l * x[:, 0:1]) * np.cos(2 * np.pi * x[:, 1:2])


def v_sol(x):
    Re = x[:, 2:3]
    nu = 1 / Re
    l = 1 / (2 * nu) - np.sqrt(1 / (4 * nu**2) + 4 * np.pi**2)
    return l / (2 * np.pi) * np.exp(l * x[:, 0:1]) * np.sin(2 * np.pi * x[:, 1:2])


def p_sol(x):
    Re = x[:, 2:3]
    nu = 1 / Re
    l = 1 / (2 * nu) - np.sqrt(1 / (4 * nu**2) + 4 * np.pi**2)
    return 1 / 2 * (1 - np.exp(2 * l * x[:, 0:1]))


def boundary_outflow(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], 1)


def input_transform(range, bias):
    def input_norm(X):
        X_norm = X.clone()
        X_norm[:, 0] = (X[:, 0] - bias[0]) / range[0]
        X_norm[:, 1] = (X[:, 1] - bias[1]) / range[1]
        X_norm[:, 2] = (X[:, 2] - bias[2]) / range[2]
        return X_norm

    return input_norm


def get_model(
    config,
    x_params_fixed=None,
    param_selected_strategy="uniform",
    max_replay_num_params=None,
):

    spatial_domain = dde.geometry.Rectangle(xmin=[-0.5, -0.5], xmax=[1, 1.5])
    boundary_condition_u = dde.icbc.DirichletBC(
        spatial_domain, u_sol, lambda _, on_boundary: on_boundary, component=0
    )
    boundary_condition_v = dde.icbc.DirichletBC(
        spatial_domain, v_sol, lambda _, on_boundary: on_boundary, component=1
    )
    boundary_condition_right_p = dde.icbc.DirichletBC(
        spatial_domain, p_sol, boundary_outflow, component=2
    )
    paramdomain = dde.geometry.Parameter1D(5.0, 500.0)
    param_grid_points = np.linspace(5.0, 500.0, 100)[:, np.newaxis]
    paramdomain.set_grid_points(np.around(param_grid_points, decimals=4))

    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    num_params = config["num_params"]

    data = dde.data.ParamPDE(
        spatial_domain,
        paramdomain,
        pde,
        [boundary_condition_u, boundary_condition_v, boundary_condition_right_p],
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_test=10000,
        train_distribution="uniform",
        num_params=num_params,
        x_params_fixed=x_params_fixed,
        param_select_strategy=param_selected_strategy,
        max_replay_num_params=max_replay_num_params,
    )
    configure_replay_sampling(data, config.get("replay_sample_mode", "legacy_sparse"))
    if "regularize" in config and config["regularize"]:
        net = dde.nn.ParamFNN(config["layers"], "sin", "Glorot normal")
    else:
        net = dde.nn.FNN([3] + config["layers"] + [3], "sin", "Glorot normal")

    input_norm = input_transform([1.0, 1.0, 250.0], [0.0, 0.5, 250.0])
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
    monitor_x = np.linspace(-0.5, 1.0, 100, dtype=cfg.real(np))
    monitor_y = np.linspace(-0.5, 1.5, 100, dtype=cfg.real(np))
    monitor_xx, monitor_yy = np.meshgrid(monitor_x, monitor_y)
    configure_analytic_monitor(
        config,
        model,
        save_path,
        parameter_grid=model.data.paramdomain.grid_points,
        parameter_names=("Re",),
        spatial_inputs=np.column_stack((monitor_xx.ravel(), monitor_yy.ravel())),
        truth_function=lambda inputs: np.hstack(
            (u_sol(inputs), v_sol(inputs), p_sol(inputs))
        ),
        output_names=("u", "v", "p"),
        source="Kovasznay analytic solution",
    )
    if "resample_every" in config:
        resample_every = config["resample_every"]

    model.compile("adam", lr=0.001, regularize_param=adam_regularize_param)
    losshistory, train_state = model.train(
        iterations=config["adam_iterations"], resample_every=resample_every
    )
    train_time_adam = model.get_time_cost()

    if config.get("freeze_parameter_branch_lbfgs", False):
        config["frozen_parameter_branch_numel"] = freeze_parameter_branch(model.net)

    model.compile("L-BFGS-B", regularize_param=lbfgs_regularize_param)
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
    params_visual = np.array([5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0])[
        :, np.newaxis
    ]

    metric_list = ["mse", "l2 relative error", "max absolute error"]
    test_errors = []
    for i in range(params.shape[0]):
        param = params[i, :]

        (
            errors,
            u_pred_grid,
            v_pred_grid,
            p_pred_grid,
            u_true_grid,
            v_true_grid,
            p_true_grid,
        ) = evaluate_param(model, param, metric_list)

        test_errors.append(errors)

        if plot and param.tolist() in params_visual.tolist():

            plot_param(
                u_pred_grid,
                v_pred_grid,
                p_pred_grid,
                u_true_grid,
                v_true_grid,
                p_true_grid,
                model_dir,
                param,
            )

    test_errors = np.array(test_errors)
    mean_errors = np.hstack((np.nan, np.mean(test_errors[:, 1:], axis=0)))
    test_errors = np.vstack((test_errors, mean_errors))

    header = "param" + "   "
    for metric in metric_list:
        header += metric + "_u" + "   " + metric + "_v" + "   " + metric + "_p" + "   "
    header += "mean_residual"

    np.savetxt(model_dir + "/test_errors.txt", test_errors, header=header)
    if plot:
        plt.show()


def evaluate_param(model, param, metric_list):
    x = np.linspace(-0.5, 1.0, 100)
    y = np.linspace(-0.5, 1.5, 100)
    X, Y = np.meshgrid(x, y)
    X_star = np.hstack((X.flatten()[:, None], Y.flatten()[:, None]))

    Param = np.ones((X_star.shape[0], 1)) * param
    X_corrds_with_param = np.hstack((X_star, Param))

    u_true = u_sol(X_corrds_with_param)
    v_true = v_sol(X_corrds_with_param)
    p_true = p_sol(X_corrds_with_param)

    output = model.predict(X_corrds_with_param)
    u_pred = output[:, 0]
    v_pred = output[:, 1]
    p_pred = output[:, 2]

    u_true_grid = u_true.reshape(X.shape)
    v_true_grid = v_true.reshape(X.shape)
    p_true_grid = p_true.reshape(X.shape)
    u_pred_grid = u_pred.reshape(X.shape)
    v_pred_grid = v_pred.reshape(X.shape)
    p_pred_grid = p_pred.reshape(X.shape)

    errors = []
    print(f"Kovasznay flow Re: {param}")
    for metric in metric_list:
        metric_fn = dde.metrics.get(metric)
        error_metric = [
            metric_fn(u_true_grid, u_pred_grid).astype(float),
            metric_fn(v_true_grid, v_pred_grid).astype(float),
            metric_fn(p_true_grid, p_pred_grid).astype(float),
        ]
        errors = errors + error_metric
        print(metric + ": ", error_metric)

    f = model.predict(X_corrds_with_param, operator=pde)
    residual = np.mean(np.absolute(f))
    print("Residual: ", residual)

    errors = param.tolist() + errors + [residual]

    return (
        errors,
        u_pred_grid,
        v_pred_grid,
        p_pred_grid,
        u_true_grid,
        v_true_grid,
        p_true_grid,
    )


def plot_param(
    u_pred_grid,
    v_pred_grid,
    p_pred_grid,
    u_true_grid,
    v_true_grid,
    p_true_grid,
    model_dir,
    param,
    pic_tile="",
):
    extent = (-0.5, 1.0, -0.5, 1.5)
    plot_field_comparison_grid(
        (u_pred_grid, v_pred_grid, p_pred_grid),
        (u_true_grid, v_true_grid, p_true_grid),
        component_labels=(r"$u$", r"$v$", r"$p$"),
        extent=extent,
        output_path=(
            model_dir + pic_tile + "Kovasznay_flow_param_" + "%.2e" % param[0]
        ),
        figure_title=rf"Kovasznay flow ($Re={float(param[0]):.3g}$)",
    )


# Re [5,500], log10(Re) [0.7,2.7]
# 大的Re相对误差大，需要大loss weight
def balance_func(x, exponent=1.0):
    """返回 Kovasznay 的参数先验权重。

    默认 ``exponent=1`` 严格保持原来的 ``log10(Re)``。其他指数只用于
    reviewer prior-sensitivity：0 为均匀先验，0.5 为弱先验，-1 为反向先验。
    """
    return np.log10(x) ** exponent


def Kovasznay_loss_weight(x_params, exponent=1.0):
    loss_weight = np.ones(x_params.shape[0], dtype=cfg.real(np))
    loss_weight = loss_weight * balance_func(x_params[:, 0], exponent=exponent)
    return loss_weight


# 让Re小的更容易选中
def Kovasznay_active_search_func(loss, param, exponent=1.0):
    loss_transformed = balance_func(float(param[0]), exponent=exponent) * loss
    return loss_transformed.astype(float)


def Kovasznay_search_space_transform(x):
    y = x.copy()
    if len(x.shape) == 1:
        y[0] = np.log10(x[0])
    else:
        y[:, 0] = np.log10(x[:, 0])
    return y


def Kovasznay_search_space_inverse_transform(x):
    y = x.copy()
    if len(x.shape) == 1:
        y[0] = 10 ** x[0]
    else:
        y[:, 0] = 10 ** x[:, 0]
    return y


def run_Kovasznay_flow(
    method,
    times=1,
    train=False,
    test=True,
    post_process=False,
    run_indices=None,
    search_mode=None,
    bayesian_random_state=None,
    resume=False,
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
        "num_domain": 3000,
        "num_boundary": 400,
        "num_params": 10,
        "layers": [50] * 4,
        "adam_iterations": 10000,
        "lbfgs_iterations": 10000,
    }
    x_params_fixed = None
    max_replay_num_params = None
    reviewer_weight_only = False

    if method == "uniform":
        model_dir = "./multi_params/uniform/"
        param_select_strategy = "uniform"
        random_seeds = [0, 1, 2]
    elif method == "fixed":
        model_dir = "./multi_params/fixed/"
        param_select_strategy = "fixed"
        x_params_fixed = np.array(
            [5.0, 10.0, 20.0, 50.0, 70.0, 100.0, 200.0, 300.0, 400.0, 500.0]
        )[:, np.newaxis]
        random_seeds = [0, 1, 2]
    elif method == "fixed_weighted":
        model_dir = "./multi_params/fixed_weighted/"
        param_select_strategy = "fixed"
        x_params_fixed = np.array(
            [5.0, 10.0, 20.0, 50.0, 70.0, 100.0, 200.0, 300.0, 400.0, 500.0]
        )[:, np.newaxis]
        config["resample_every"] = 1000
        config["reviewer_ablation"] = "weight_only_fixed_set"
        reviewer_weight_only = True
        cfg.bayesian_n_iter = 15
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [10]
        cfg.loss_weight_func = Kovasznay_loss_weight
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        random_seeds = [0, 1, 2]
    # elif method == "fixed_random":
    #     model_dir = "./multi_params/fixed_random/"
    #     param_select_strategy = "fixed_random"
    #     x_params_fixed = np.array([5., 10., 50., 100., 500.])[:, np.newaxis]

    elif method == "active_greedy":
        model_dir = "./multi_params/active_greedy/"
        param_select_strategy = "active_greedy"
        config["resample_every"] = 1000
        # random_seeds = [0, 1, 2]
        random_seeds = [0, 1, 2]
    # elif method == "active_greedy_replay":
    #     model_dir = "./multi_params/active_greedy_replay/"
    #     param_select_strategy = "active_greedy_replay"
    #     config["resample_every"] = 500
    #     max_replay_num_params = 20
    # elif method == "active_greedy_regularize":
    #     model_dir = "./multi_params/active_greedy_regularize/"
    #     param_select_strategy = "active_greedy"
    #     config["resample_every"] = 1000
    #     config["layers"] = [[[2, 50], [1, 50]], 50, 50, 50, 3]
    #     config["regularize"] = 0.001
    # elif method == "active_greedy_replay_regularize":
    #     model_dir = "./multi_params/active_greedy_replay_regularize/"
    #     param_select_strategy = "active_greedy_replay"
    #     config["resample_every"] = 500
    #     max_replay_num_params = 20
    #     config["layers"] = [[[2, 50], [1, 50]], 50, 50, 50, 3]
    #     config["regularize"] = 0.001

    elif method == "active_cl":
        cfg.bayesian_n_iter = 15
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [10]
        cfg.loss_weight_func = Kovasznay_loss_weight
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        model_dir = "./multi_params/active_cl/"
        param_select_strategy = "active_cl"
        config["resample_every"] = 1000
        random_seeds = [0, 1, 2]
    elif method == "active_cl_replay":
        cfg.bayesian_n_iter = 15
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [10]
        cfg.loss_weight_func = Kovasznay_loss_weight
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        # cfg.active_search_func = Kovasznay_active_search_func
        model_dir = "./multi_params/active_cl_replay/"
        param_select_strategy = "active_cl_replay"
        config["resample_every"] = 500
        max_replay_num_params = 20
        # random_seeds = [0, 1, 2]
        random_seeds = [0, 1, 2]
    # elif method == "active_cl_regularize":
    #     model_dir = "./multi_params/active_cl_regularize/"
    #     param_select_strategy = "active_cl"
    #     config["resample_every"] = 1000
    #     config["layers"] = [[[2, 50], [1, 50]], 50, 50, 50, 3]
    #     config["regularize"] = 0.001
    elif method == "active_cl_replay_regularize":
        cfg.bayesian_n_iter = 15
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [10]
        cfg.loss_weight_func = Kovasznay_loss_weight
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        model_dir = "./multi_params/active_cl_replay_regularize/"
        param_select_strategy = "active_cl_replay"
        config["resample_every"] = 500
        max_replay_num_params = 20
        config["layers"] = [[[2, 50], [1, 50]], 50, 50, 50, 3]
        configure_acr2_defaults(config, 0.01)
        random_seeds = [0, 1, 2]
    else:
        raise ValueError("method not found")

    # 显式调参覆盖；不传时保持论文默认配置。
    if config_overrides:
        allowed_overrides = {
            "num_domain", "num_boundary", "num_params", "layers",
            "adam_iterations", "lbfgs_iterations", "resample_every",
            "regularize", "optimizer_regularize_param",
            "optimizer_regularize_adam_only",
            "freeze_parameter_branch_lbfgs", "replay_sample_mode",
        } | MONITOR_CONFIG_KEYS
        unknown = set(config_overrides) - allowed_overrides
        if unknown:
            raise ValueError(f"Unsupported Kovasznay config overrides: {sorted(unknown)}")
        config.update(config_overrides)
    if max_replay_num_params_override is not None:
        max_replay_num_params = int(max_replay_num_params_override)

    if search_overrides:
        if not (param_select_strategy.startswith("active_cl") or reviewer_weight_only):
            raise ValueError("Kovasznay search overrides only support active_cl methods")
        allowed_search_overrides = {
            "bayesian_kappa", "bayesian_length_scale", "bayesian_n_iter",
            "bayesian_proposal_mode", "bayesian_diversity_strength",
            "bayesian_diversity_radius", "bayesian_grid_coverage_weight",
            "coverage_include_corners", "loss_transform_policy",
            "bayesian_use_observed_selected_loss", "replay_explore_first",
            "exp_coeff", "exp_coeff_dynamic", "apply_training_balance",
            "apply_search_balance", "use_pde_loss",
            "search_space_transform", "balance_exponent",
        }
        unknown = set(search_overrides) - allowed_search_overrides
        if unknown:
            raise ValueError(f"Unsupported Kovasznay search overrides: {sorted(unknown)}")
        scalar_fields = {
            "bayesian_kappa": float, "bayesian_n_iter": int,
            "bayesian_proposal_mode": str, "bayesian_diversity_strength": float,
            "bayesian_diversity_radius": float,
            "bayesian_grid_coverage_weight": float,
            "bayesian_use_observed_selected_loss": bool,
            "replay_explore_first": bool,
            "loss_transform_policy": str, "exp_coeff": float,
            "exp_coeff_dynamic": float,
            "use_pde_loss": bool,
        }
        for name, converter in scalar_fields.items():
            if name in search_overrides:
                setattr(cfg, name, converter(search_overrides[name]))
        if "bayesian_length_scale" in search_overrides:
            length_scale = search_overrides["bayesian_length_scale"]
            cfg.bayesian_length_scale = (
                [float(value) for value in length_scale]
                if isinstance(length_scale, (list, tuple, np.ndarray))
                else float(length_scale)
            )
        if "coverage_include_corners" in search_overrides:
            cfg.bayesian_coverage_include_corners = bool(
                search_overrides["coverage_include_corners"]
            )
        balance_exponent = float(search_overrides.get("balance_exponent", 1.0))
        apply_weighting_switches(
            apply_training_balance=search_overrides.get(
                "apply_training_balance"
            ),
            apply_search_balance=search_overrides.get("apply_search_balance"),
            training_weight_func=partial(
                Kovasznay_loss_weight, exponent=balance_exponent
            ),
            search_weight_func=partial(
                Kovasznay_active_search_func, exponent=balance_exponent
            ),
        )
        if "search_space_transform" in search_overrides:
            transform_mode = str(search_overrides["search_space_transform"])
            if transform_mode == "log10":
                cfg.search_space_tranform = Kovasznay_search_space_transform
                cfg.search_space_inverse_tranform = (
                    Kovasznay_search_space_inverse_transform
                )
            elif transform_mode != "none":
                raise ValueError(
                    f"Unsupported Kovasznay search transform: {transform_mode}"
                )
        config["search_tuning"] = dict(search_overrides)

    selected_runs = range(times) if run_indices is None else run_indices
    for i in selected_runs:
        if random_seeds is not None:
            if random_seeds[i] == None:
                continue
            cfg.random_seed = random_seeds[i]
            cfg.set_random_seed(cfg.random_seed)

        print(f"Start training Kovasznay flow, method:{method}")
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
        model_exists = any(
            item.startswith("model") for item in os.listdir(model_dir_run)
        )
        if train and not (resume and model_exists):
            train_model(config, model, save_path=model_dir_run)
        if test and not (
            resume and os.path.exists(model_dir_run + "/test_errors.txt")
        ):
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
        # "fixed_random",
        "active_greedy",
        # "active_greedy_replay", "active_greedy_regularize", "active_greedy_replay_regularize",
        "active_cl",
        "active_cl_replay",
        "active_cl_replay_regularize",
    ]

    result_txt = "method & mse u & mse v & mse p & l2 rel u & l2 rel v & l2 rel p & PDE-Res & time \n"
    for method in method_list:
        model_dir = f"./multi_params/{method}/"
        with open(model_dir + "summarize_result.json", "r") as f:
            summarize_result = json.load(f)

        time = (
            "{:.3e}".format(summarize_result["train_time_adam"][0])
            + "+"
            + "{:.3e}".format(summarize_result["train_time_lbfgs"][0])
        )
        mse_u = (
            "{:.3e}".format(summarize_result["test_error"][0][0])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][0])
            + ")"
        )
        mse_v = (
            "{:.3e}".format(summarize_result["test_error"][0][1])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][1])
            + ")"
        )
        mse_p = (
            "{:.3e}".format(summarize_result["test_error"][0][2])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][2])
            + ")"
        )
        l2_rel_u = (
            "{:.3e}".format(summarize_result["test_error"][0][3])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][3])
            + ")"
        )
        l2_rel_v = (
            "{:.3e}".format(summarize_result["test_error"][0][4])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][4])
            + ")"
        )
        l2_rel_p = (
            "{:.3e}".format(summarize_result["test_error"][0][5])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][5])
            + ")"
        )
        pde_res = (
            "{:.3e}".format(summarize_result["test_error"][0][9])
            + "(std:"
            + "{:.3e}".format(summarize_result["test_error"][1][9])
            + ")"
        )
        result_txt += f"{method}   &   {mse_u}   &   {mse_v}   &   {mse_p}   &   {l2_rel_u}   &   {l2_rel_v}   &   {l2_rel_p}   &   {pde_res}   &   {time} \n"

    print(result_txt)
    with open("./multi_params/result.txt", "w") as f:
        f.write(result_txt)

    result_latex1 = "& Method & MSE_u($\\times10^{-4}$) & MSE_v($\\times10^{-4}$) & MSE_p($\\times10^{-4}$) & Res-PDE($\\times10^{-2}$)\n"
    result_latex2 = "& Method & L2-rel_u($\\times10^{-2}$) & L2-rel_v($\\times10^{-2}$) & L2-rel_p($\\times10^{-2}$)\n"
    for method in method_list:
        model_dir = f"./multi_params/{method}/"
        with open(model_dir + "summarize_result.json", "r") as f:
            summarize_result = json.load(f)

        mse_u = (
            "{:.3f}".format(summarize_result["test_error"][0][0] / 1e-4)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][0] / 1e-4)
        )
        mse_v = (
            "{:.3f}".format(summarize_result["test_error"][0][1] / 1e-4)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][1] / 1e-4)
        )
        mse_p = (
            "{:.3f}".format(summarize_result["test_error"][0][2] / 1e-4)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][2] / 1e-4)
        )
        l2_rel_u = (
            "{:.3f}".format(summarize_result["test_error"][0][3] / 1e-2)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][3] / 1e-2)
        )
        l2_rel_v = (
            "{:.3f}".format(summarize_result["test_error"][0][4] / 1e-2)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][4] / 1e-2)
        )
        l2_rel_p = (
            "{:.3f}".format(summarize_result["test_error"][0][5] / 1e-2)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][5] / 1e-2)
        )
        pde_res = (
            "{:.3f}".format(summarize_result["test_error"][0][9] / 1e-2)
            + "\pm"
            + "{:.3f}".format(summarize_result["test_error"][1][9] / 1e-2)
        )

        result_latex1 += f"&   {method}   &   ${mse_u}$   &   ${mse_v}$   &   ${mse_p}$   &   ${pde_res}$ \n"
        result_latex2 += (
            f"&   {method}   &   ${l2_rel_u}$   &   ${l2_rel_v}$   &   ${l2_rel_p}$ \n"
        )

    result_latex = result_latex1 + "\n" + result_latex2
    print(result_latex)
    with open("./multi_params/result_latex.txt", "w") as f:
        f.write(result_latex)


def finetune_Kovasznay_flow():
    config = {
        "num_domain": 3000,
        "num_boundary": 400,
        "num_params": 10,
        "layers": [50] * 4,
        "adam_iterations": 10000,
        "lbfgs_iterations": 10000,
    }

    pretrain_model_dir = (
        os.getcwd()
        + "/multi_params/active_cl_replay/run_2_seed_3/model-2024-09-16-23-16.pt"
    )
    finetune_layers_sizes = [50, 30, 3]
    finetune_param = np.array([60.0])
    metric_list = ["mse", "l2 relative error", "max absolute error"]
    model_dir = os.getcwd() + "/multi_params/finetune/"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    adam_iters = 1000
    lbfgs_iters = 2000

    model = get_model(config)
    model.restore(pretrain_model_dir)
    finetune_model = dde.FinetuneModel(model, finetune_layers_sizes)
    finetune_model.net.regularizer = None
    print("pretrain model loss:")
    model.test_param(finetune_param[np.newaxis, :])

    finetune_model.compile(
        "adam", lr=0.001, finetune_param=finetune_param[np.newaxis, :]
    )

    print("error before fine-tuning:")
    (
        errors,
        u_pred_grid,
        v_pred_grid,
        p_pred_grid,
        u_true_grid,
        v_true_grid,
        p_true_grid,
    ) = evaluate_param(model, finetune_param, metric_list)
    plot_param(
        u_pred_grid,
        v_pred_grid,
        p_pred_grid,
        u_true_grid,
        v_true_grid,
        p_true_grid,
        model_dir,
        finetune_param,
        pic_tile="pretrain_",
    )

    losshistory, train_state = finetune_model.train(iterations=adam_iters)
    train_time_adam = model.get_time_cost()

    finetune_model.net.regularizer = None
    finetune_model.compile("L-BFGS-B", finetune_param=finetune_param[np.newaxis, :])
    losshistory, train_state = finetune_model.train(iterations=lbfgs_iters)
    train_time_lbfgs = model.get_time_cost()

    print("error after fine-tuning:")
    (
        errors,
        u_pred_grid,
        v_pred_grid,
        p_pred_grid,
        u_true_grid,
        v_true_grid,
        p_true_grid,
    ) = evaluate_param(finetune_model, finetune_param, metric_list)
    plot_param(
        u_pred_grid,
        v_pred_grid,
        p_pred_grid,
        u_true_grid,
        v_true_grid,
        p_true_grid,
        model_dir,
        finetune_param,
        pic_tile="finetune_",
    )
    plt.show()

    if not os.path.exists(model_dir):
        os.mkdir(model_dir)
    model.save(model_dir)


def plot_loss_curve():
    model_dir = os.getcwd() + f"/multi_params/active_cl_replay_regularize/run_0_seed_0/"
    loss_file = model_dir + "/loss.dat"
    save_file = model_dir + "/loss_curve.png"
    legend = [
        "PDE loss momentum_x",
        "PDE loss momentum_y",
        "PDE loss continuity",
        "BC loss u",
        "BC loss v",
        "BC loss p",
    ]
    plot_results.plot_loss_curve(loss_file, save_file, legend)


def plot_error_distribution():
    model_dir = os.getcwd() + f"/multi_params/active_cl_replay/run_0_seed_0/"
    loss_file = model_dir + "/test_errors.txt"
    save_file = model_dir
    param_name = "$Re$"
    metrics = [
        [[1, 2, 3], "MSE"],
        [[4, 5, 6], "L2 relative error"],
        [10, "PDE Residual"],
    ]
    legend = ["$u$", "$v$", "$p$"]
    plot_results.plot_error_distribution1d(
        loss_file, save_file, param_name, metrics, legend=legend, y_log=True
    )


if __name__ == "__main__":

    # device = torch.device("cuda:1")
    # torch.cuda.set_device(device)
    # cfg.use_pde_loss = True

    # method = "active_greedy_replay_regularize"
    # times = 3
    # random_seeds = [0, 1, 2]
    # train = True
    # post_process = True
    # run_Kovasznay_flow(method, times, random_seeds, train, post_process)
    #
    # for method in [
    #                 "active_greedy",
    #                 "active_cl",
    #                "active_cl_replay",
    #                "active_cl_replay_regularize"
    #                ]:
    #     times = 3
    #     train = True
    #     test = False
    #     post_process = True
    #     run_Kovasznay_flow(method, times, train, test, post_process)

    # result_to_table()

    # finetune_Kovasznay_flow()

    # uniform   &   3.324e-03(std:9.396e-04)   &   3.914e-03(std:3.405e-04)   &   9.058e-02(std:1.621e-02)
    # &   1.378e-02(std:1.669e-03)   &   1.269e-01(std:9.943e-03)   &   8.457e-02(std:1.075e-02)   &   4.419e-02(std:5.939e-03)

    # fixed & 7.126e-04(std: 7.402e-04) & 4.654e-04(std: 5.534e-04) & 1.755e-03(std: 2.198e-03) & 1.622e-02(
    #     std: 9.879e-03) & 8.996e-01(std: 8.339e-01) & 3.555e-01(std: 3.478e-01) & 3.612e-02(std: 2.592e-02)

    plot_error_distribution()
    # plot_loss_curve()
