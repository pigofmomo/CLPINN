import torch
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
    configure_structured_scalar_monitor,
)
from cl_pinn.paths import case_data_path
from cl_pinn.visualization import plot_scalar_triptych
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import json

def gen_testdata(param):
    nu = param[0]
    rho = param[1]
    file_name = case_data_path(
        "allen_cahn", "AllenCahn_nu_%.2e_rho_%.2e.npy" % (nu, rho)
    )
    u_data = np.load(file_name).astype(cfg.real(np), copy=False)

    return u_data

def pde(x, y):
    nu = x[:, 2:3]
    rho = x[:, 3:4]
    dy_t = dde.grad.jacobian(y, x, i=0, j=1)
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    residue = dy_t - nu * dy_xx - rho * (y - y**3)

    return residue

def input_transform(range, bias):
    def input_norm(X):
        X_norm = X.clone()
        X_norm[:, 0] = (X[:, 0] - bias[0]) / range[0]
        X_norm[:, 1] = (X[:, 1] - bias[1]) / range[1]
        X_norm[:, 2] = (X[:, 2] - bias[2]) / range[2]
        X_norm[:, 3] = (X[:, 3] - bias[3]) / range[3]
        return X_norm
    return input_norm

def output_transform(x, y):
    return x[:, 0:1]**2 * torch.cos(np.pi * x[:, 0:1]) + x[:, 1:2] * (1 - x[:, 0:1]**2) * y

def get_model(config, x_params_fixed=None, param_selected_strategy='uniform', max_replay_num_params=None):

    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    paramdomain = dde.geometry.Parameter2D([0.001, 3.],[0.1, 5.])
    nu_grid_points = np.hstack((np.linspace(0.001, 0.009, 9), np.linspace(0.01, 0.1, 10)))[:, np.newaxis]
    rho_grid_points = np.linspace(3., 5., 5)[:, np.newaxis]
    paramdomain.set_grid_points(np.around(nu_grid_points, decimals=4), np.around(rho_grid_points, decimals=4))

    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    num_initial = config["num_initial"]
    num_params = config["num_params"]

    data = dde.data.ParamTimePDE(
        geomtime, paramdomain, pde, [], num_domain=num_domain,
        num_boundary=num_boundary, num_initial=num_initial, num_params=num_params,
        train_distribution="uniform",
        x_params_fixed=x_params_fixed, param_select_strategy=param_selected_strategy,
        max_replay_num_params=max_replay_num_params
    )
    configure_replay_sampling(data, config.get("replay_sample_mode", "legacy_sparse"))
    if "regularize" in config and config["regularize"]:
        net = dde.nn.ParamFNN(config["layers"], "sin", "Glorot normal")
    else:
        net = dde.nn.FNN([4] + config["layers"] + [1], "sin", "Glorot normal")

    net.apply_output_transform(output_transform)
    input_norm = input_transform([1.0, 1.0, 0.1, 1.0], [0., 0., 0., 4.])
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
    monitor_x = np.linspace(-1, 1, 201, dtype=cfg.real(np))
    monitor_t = np.linspace(0, 1, 101, dtype=cfg.real(np))
    monitor_xx, monitor_tt = np.meshgrid(monitor_x, monitor_t)
    configure_structured_scalar_monitor(
        config,
        model,
        save_path,
        parameter_grid=model.data.paramdomain.grid_points,
        parameter_names=("nu", "rho"),
        spatial_inputs=np.column_stack((monitor_xx.ravel(), monitor_tt.ravel())),
        truth_loader=lambda parameter: gen_testdata(parameter.tolist()),
        source="data/cases/allen_cahn/AllenCahn_nu_*_rho_*.npy",
    )
    if 'resample_every' in config:
        resample_every = config['resample_every']

    model.compile("adam", lr=0.001, regularize_param=adam_regularize_param)
    losshistory, train_state = model.train(iterations=config["adam_iterations"], resample_every=resample_every)
    train_time_adam = model.get_time_cost()

    if config.get("freeze_parameter_branch_lbfgs", False):
        config["frozen_parameter_branch_numel"] = freeze_parameter_branch(model.net)

    model.compile("L-BFGS-B", regularize_param=lbfgs_regularize_param)
    losshistory, train_state = model.train(iterations=config["lbfgs_iterations"], resample_every=resample_every)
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
    nu_visual = np.array([0.001, 0.01, 0.1])
    rho_visual = np.array([3., 4., 5.])
    params_visual = np.array(np.meshgrid(nu_visual, rho_visual)).T.reshape(-1, 2)

    metric_list = ["mse", "l2 relative error", "max absolute error"]
    test_errors = []

    for i in range(params.shape[0]):
        param = params[i, :]

        errors, Y_pred_grid, Y_true_grid = evaluate_param(model, param, metric_list)
        test_errors.append(errors)

        if plot and param.tolist() in params_visual.tolist():
            plot_param(Y_pred_grid, Y_true_grid, model_dir, param)

    test_errors = np.array(test_errors)
    mean_errors = np.hstack((np.nan, np.nan, np.mean(test_errors[:, 2:], axis=0)))
    test_errors = np.vstack((test_errors, mean_errors))
    np.savetxt(model_dir + "/test_errors.txt", test_errors, header="nu rho " + " ".join(metric_list) + " mean_residue")
    if plot:
        plt.show()

def evaluate_param(model, param, metric_list):
    x = np.linspace(-1, 1, 201)
    t = np.linspace(0, 1, 101)
    xx, tt = np.meshgrid(x, t)
    X = np.vstack((np.ravel(xx), np.ravel(tt))).T

    Param = np.ones((X.shape[0], 1)) * param
    X_corrds_with_param = np.hstack((X, Param))
    Y_true_grid = np.array(gen_testdata(param.tolist()))
    Y_pred = model.predict(X_corrds_with_param)
    Y_pred_grid = Y_pred.reshape(xx.shape)

    f = model.predict(X_corrds_with_param, operator=pde)
    mean_residue = np.mean(np.absolute(f))
    errors = []
    for metric in metric_list:
        metric_fn = dde.metrics.get(metric)
        errors.append(metric_fn(Y_true_grid, Y_pred_grid).astype(float))

    print(f"AllenCahn param : {param}" + f"  errors: {errors}" + f"  mean residue: {mean_residue}")
    errors = param.tolist() + errors + [mean_residue]

    return errors, Y_pred_grid, Y_true_grid

def plot_param(Y_pred_grid, Y_true_grid, model_dir, param, pic_tile=""):
    extent = (0.0, 1.0, -1.0, 1.0)
    plot_scalar_triptych(
        Y_pred_grid,
        Y_true_grid,
        extent=extent,
        output_path=(
            model_dir
            + pic_tile
            + "Allen_Cahn_param_"
            + "%.2e" % param[0]
            + "_"
            + "%.2e" % param[1]
        ),
        figure_title=(
            rf"Allen--Cahn equation ($\nu={float(param[0]):.2e}$, "
            rf"$\rho={float(param[1]):.2e}$)"
        ),
        x_label=r"$t$",
        y_label=r"$x$",
        transpose=True,
    )

def balance_func(x, y):
    return np.exp(- np.log10(x) * 2) * y ** 3

def Allen_Cahn_loss_weight(x_params):
    loss_weight = np.ones(x_params.shape[0], dtype=cfg.real(np))
    # loss_weight = loss_weight * np.exp(- np.log10(x_params[:, 0]) * 2) * x_params[:, 1] ** 3
    loss_weight = loss_weight * balance_func(x_params[:, 0], x_params[:, 1])
    return loss_weight

def Allen_Cahn_active_search_func(loss, param):
    loss_transformed = loss * np.exp( - np.log10(float(param[0])) * 2 ) * float(param[1]) ** 3
    loss_transformed = loss * balance_func(float(param[0]), float(param[1]))
    return loss_transformed.astype(float)

def Allen_Cahn_search_space_transform(x):
    y = x.copy()
    if len(x.shape) == 1:
        y[0] = np.log10(x[0])
    else:
        y[:, 0] = np.log10(x[:, 0])
    return y

def Allen_Cahn_search_space_inverse_transform(x):
    y = x.copy()
    if len(x.shape) == 1:
        y[0] = 10 ** x[0]
    else:
        y[:, 0] = 10 ** x[:, 0]
    return y

def run_Allen_Cahn(
    method,
    times=1,
    train=False,
    test=True,
    post_process=False,
    resume=False,
    search_mode=None,
    bayesian_random_state=None,
    run_indices=None,
    config_overrides=None,
    search_overrides=None,
    max_replay_num_params_override=None,
):
    reset_global_config()
    if search_mode is not None:
        cfg.bayesian_search_mode = search_mode
    if bayesian_random_state is not None:
        cfg.bayesian_random_state = bayesian_random_state

    config = {"num_domain": 10000, "num_boundary": 0, "num_initial": 0, "num_params": 9,
              "layers": [50] * 4, "adam_iterations": 20000, "lbfgs_iterations": 10000}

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
        nu_fixed = np.array([0.001, 0.01, 0.1])
        rho_fixed = np.array([3., 4., 5.])
        x_params_fixed = np.array(np.meshgrid(nu_fixed, rho_fixed)).T.reshape(-1, 2)
        random_seeds = [0, 1, 2]
    elif method == "fixed_weighted":
        # 无 BO + 有动态权重：固定参数集合不变，只刷新 Eq. (4) 的 loss 历史。
        model_dir = "./multi_params/fixed_weighted/"
        param_select_strategy = "fixed"
        nu_fixed = np.array([0.001, 0.01, 0.1])
        rho_fixed = np.array([3.0, 4.0, 5.0])
        x_params_fixed = np.array(np.meshgrid(nu_fixed, rho_fixed)).T.reshape(-1, 2)
        config["resample_every"] = 2000
        config["reviewer_ablation"] = "weight_only_fixed_set"
        reviewer_weight_only = True
        cfg.bayesian_n_iter = 20
        cfg.bayesian_kappa = 5
        cfg.loss_weight_func = Allen_Cahn_loss_weight
        cfg.exp_coeff = 2
        cfg.exp_coeff_dynamic = -2
        cfg.bayesian_length_scale = [0.1, 1]
        random_seeds = [0, 1, 2]
    # elif method == "fixed_random":
    #     model_dir = "./multi_params/fixed_random/"
    #     param_select_strategy = "fixed_random"
    #     nu_fixed = np.array([0.001, 0.1])
    #     rho_fixed = np.array([3., 5.])
    #     x_params_fixed = np.array(np.meshgrid(nu_fixed, rho_fixed)).T.reshape(-1, 2)

    elif method == "active_greedy":
        model_dir = "./multi_params/active_greedy/"
        param_select_strategy = "active_greedy"
        config["resample_every"] = 2000
        random_seeds = [0, 1, 2]
    # elif method == "active_greedy_replay":
    #     model_dir = "./multi_params/active_greedy_replay/"
    #     param_select_strategy = "active_greedy_replay"
    #     config["resample_every"] = 1000
    #     max_replay_num_params = 18
    # elif method == "active_greedy_regularize":
    #     model_dir = "./multi_params/active_greedy_regularize/"
    #     param_select_strategy = "active_greedy"
    #     config["resample_every"] = 2000
    #     config["layers"] = [[[2, 50], [2, 50]], 50, 50, 50, 1]
    #     config["regularize"] = 0.001
    # elif method == "active_greedy_replay_regularize":
    #     model_dir = "./multi_params/active_greedy_replay_regularize/"
    #     param_select_strategy = "active_greedy_replay"
    #     config["resample_every"] = 1000
    #     max_replay_num_params = 18
    #     config["layers"] = [[[2, 50], [2, 50]], 50, 50, 50, 1]
    #     config["regularize"] = 0.001

    elif method == "active_cl":
        cfg.bayesian_n_iter = 20
        cfg.bayesian_kappa = 5
        cfg.loss_weight_func = Allen_Cahn_loss_weight
        cfg.exp_coeff = 2
        cfg.exp_coeff_dynamic = -2
        cfg.bayesian_length_scale = [0.1, 1]
        model_dir = "./multi_params/active_cl/"
        param_select_strategy = "active_cl"
        config["resample_every"] = 2000
        random_seeds = [0, 1, 2]
    elif method == "active_cl_replay":
        cfg.bayesian_n_iter = 20
        cfg.bayesian_kappa = 5
        cfg.loss_weight_func = Allen_Cahn_loss_weight
        cfg.exp_coeff = 2
        cfg.exp_coeff_dynamic = -2
        cfg.active_search_func = Allen_Cahn_active_search_func
        cfg.bayesian_length_scale = [0.1, 1]
        model_dir = "./multi_params/active_cl_replay/"
        param_select_strategy = "active_cl_replay"
        config["resample_every"] = 1000
        max_replay_num_params = 18
        random_seeds = [0, 1, 2]
    # elif method == "active_cl_regularize":
    #     model_dir = "./multi_params/active_cl_regularize/"
    #     param_select_strategy = "active_cl"
    #     config["resample_every"] = 2000
    #     config["layers"] = [[[2, 50], [2, 50]], 50, 50, 50, 1]
    #     config["regularize"] = 0.001
    elif method == "active_cl_replay_regularize":
        cfg.bayesian_n_iter = 20
        cfg.bayesian_kappa = 5
        cfg.loss_weight_func = Allen_Cahn_loss_weight
        cfg.exp_coeff = 2
        cfg.exp_coeff_dynamic = -2
        cfg.active_search_func = Allen_Cahn_active_search_func
        cfg.bayesian_length_scale = [0.1, 1]
        model_dir = "./multi_params/active_cl_replay_regularize/"
        param_select_strategy = "active_cl_replay"
        config["resample_every"] = 1000
        max_replay_num_params = 18
        config["layers"] = [[[2, 50], [2, 50]], 50, 50, 50, 1]
        configure_acr2_defaults(config, 0.001)
        random_seeds = [0, 1, 2]
    else:
        raise ValueError("method not found")

    # 调参只通过显式覆盖项改变；不传覆盖项时，论文复现配置和方法定义保持不变。
    if config_overrides:
        allowed_overrides = {
            "num_domain", "num_boundary", "num_initial", "num_params",
            "layers", "adam_iterations", "lbfgs_iterations",
            "resample_every", "regularize", "optimizer_regularize_param",
            "optimizer_regularize_adam_only",
            "freeze_parameter_branch_lbfgs",
            "replay_sample_mode",
        } | MONITOR_CONFIG_KEYS
        unknown = set(config_overrides) - allowed_overrides
        if unknown:
            raise ValueError(
                f"Unsupported Allen-Cahn config overrides: {sorted(unknown)}"
            )
        config.update(config_overrides)
    if max_replay_num_params_override is not None:
        max_replay_num_params = int(max_replay_num_params_override)

    if search_overrides:
        if not (param_select_strategy.startswith("active_cl") or reviewer_weight_only):
            raise ValueError(
                "Allen-Cahn search overrides only support active_cl methods"
            )
        # 权重函数仍为论文中的 balance_func；这里只调整既有搜索器和
        # 论文已有的静态/动态系数，不引入新的人工权重形式。
        allowed_search_overrides = {
            "bayesian_kappa", "bayesian_length_scale", "bayesian_n_iter",
            "bayesian_proposal_mode", "bayesian_diversity_strength",
            "bayesian_diversity_radius", "bayesian_grid_coverage_weight",
            "coverage_include_corners", "loss_transform_policy",
            "bayesian_use_observed_selected_loss", "replay_explore_first",
            "exp_coeff", "exp_coeff_dynamic",
            "apply_training_balance", "apply_search_balance", "use_pde_loss",
        }
        unknown = set(search_overrides) - allowed_search_overrides
        if unknown:
            raise ValueError(
                f"Unsupported Allen-Cahn search overrides: {sorted(unknown)}"
            )
        scalar_fields = {
            "bayesian_kappa": float,
            "bayesian_n_iter": int,
            "bayesian_proposal_mode": str,
            "bayesian_diversity_strength": float,
            "bayesian_diversity_radius": float,
            "bayesian_grid_coverage_weight": float,
            "bayesian_use_observed_selected_loss": bool,
            "replay_explore_first": bool,
            "loss_transform_policy": str,
            "exp_coeff": float,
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
        apply_weighting_switches(
            apply_training_balance=search_overrides.get(
                "apply_training_balance"
            ),
            apply_search_balance=search_overrides.get("apply_search_balance"),
            training_weight_func=Allen_Cahn_loss_weight,
            search_weight_func=Allen_Cahn_active_search_func,
        )
        config["search_tuning"] = dict(search_overrides)

    selected_runs = range(times) if run_indices is None else run_indices
    for i in selected_runs:
        if random_seeds is not None:
            if random_seeds[i] == None:
                continue
            cfg.random_seed = random_seeds[i]
            cfg.set_random_seed(cfg.random_seed)

        print(f"Start training Allen Cahn, method:{method}")
        print("run: ", i, " random seed: ", cfg.random_seed)

        model = get_model(config, x_params_fixed=x_params_fixed, param_selected_strategy=param_select_strategy,
                          max_replay_num_params=max_replay_num_params)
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
            resume and os.path.exists(model_dir_run + "test_errors.txt")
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
                test_errors_list.append(test_errors[-1, 2:])
        test_errors_list = np.vstack(test_errors_list)
        summarize_result["train_time_adam"] = [np.mean(train_time_adam_list).astype(float),
                                               np.std(train_time_adam_list).astype(float)]
        summarize_result["train_time_lbfgs"] = [np.mean(train_time_lbfgs_list).astype(float),
                                                np.std(train_time_lbfgs_list).astype(float)]
        summarize_result["test_error"] = [np.mean(test_errors_list, axis=0).tolist(),
                                          np.std(test_errors_list, axis=0).tolist()]
        with open(model_dir + "summarize_result.json", "w") as f:
            json.dump(summarize_result, f, indent=4, sort_keys=True)
        print("method: ", method, " summarize_result: ", summarize_result)


def result_to_table():
    method_list = ["uniform", "fixed",
                   # "fixed_random",
                   "active_greedy",
                   "active_cl", "active_cl_replay",
                   "active_cl_replay_regularize"]

    result_txt = "method & mse & l2 rel & PDE-Res & time \n"
    for method in method_list:
        model_dir = f"./multi_params/{method}/"
        with open(model_dir + "summarize_result.json", "r") as f:
            summarize_result = json.load(f)

        time = "{:.3e}".format(summarize_result["train_time_adam"][0]) + "+" + "{:.3e}".format(
            summarize_result["train_time_lbfgs"][0])
        mse = "{:.3e}".format(summarize_result["test_error"][0][0]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][0]) + ")"
        l2_rel = "{:.3e}".format(summarize_result["test_error"][0][1]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][1]) + ")"
        pde_res = "{:.3e}".format(summarize_result["test_error"][0][3]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][3]) + ")"
        result_txt += f"{method}   &   {mse}   &   {l2_rel}   &   {pde_res}   &   {time} \n"

    print(result_txt)
    with open("./multi_params/result.txt", "w") as f:
        f.write(result_txt)

    result_latex = "& Method & MSE($\\times10^{-4}$) & L2-rel($\\times10^{-2}$) & Res-PDE($\\times10^{-2}$)\n"
    for method in method_list:
        model_dir = f"./multi_params/{method}/"
        with open(model_dir + "summarize_result.json", "r") as f:
            summarize_result = json.load(f)

        mse = "{:.3f}".format(summarize_result["test_error"][0][0] / 1e-4) + "\pm" + "{:.3f}".format(
            summarize_result["test_error"][1][0] / 1e-4)
        l2_rel = "{:.3f}".format(summarize_result["test_error"][0][1] / 1e-2) + "\pm" + "{:.3f}".format(
            summarize_result["test_error"][1][1] / 1e-2)
        pde_res = "{:.3f}".format(summarize_result["test_error"][0][3] / 1e-2) + "\pm" + "{:.3f}".format(
            summarize_result["test_error"][1][3] / 1e-2)
        result_latex += f"&   {method}   &   ${mse}$   &   ${l2_rel}$   &   ${pde_res}$ \n"

    print(result_latex)
    with open("./multi_params/result_latex.txt", "w") as f:
        f.write(result_latex)

def Allen_Cahn_finetune():
    cfg.set_random_seed(0)
    config = {"num_domain": 10000, "num_boundary": 0, "num_initial": 0, "num_params": 9,
              "layers": [50] * 4, "adam_iterations": 20000, "lbfgs_iterations": 10000}

    pretrain_model_dir = os.getcwd() + "/multi_params/active_cl_replay/run_0_seed_0/model-2024-09-14-21-12.pt"
    finetune_layers_sizes = [50, 20, 1]
    finetune_param = np.array([0.01, 3.0])
    metric_list = ["mse", "l2 relative error", "max absolute error"]
    model_dir = os.getcwd() + "/multi_params/finetune/"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    adam_iters = 1000
    lbfgs_iters = 2000

    dde.finetune_pde(config, pretrain_model_dir, get_model,
                     finetune_layers_sizes, finetune_param, metric_list, model_dir,
                     adam_iters, lbfgs_iters, evaluate_param, plot_param)

def plot_loss_curve():
    model_dir = os.getcwd() + f"/multi_params/active_cl_replay_regularize/run_2_seed_2/"
    loss_file = model_dir + "/loss.dat"
    save_file = model_dir + "/loss_curve.png"
    legend = ["PDE loss"]
    plot_results.plot_loss_curve(loss_file, save_file, legend)

def plot_error_distribution():
    model_dir = os.getcwd() + f"/multi_params/active_cl_replay/run_1_seed_1/"
    loss_file = model_dir + "/test_errors.txt"
    save_file = model_dir
    param_name = ["$\\rho$", "$\\nu$"]
    metrics = [[2, "MSE"], [3, "L2 relative error"], [5, "PDE Residual"]]
    plot_results.plot_error_distribution2d(loss_file, save_file, param_name, metrics)


if __name__ == "__main__":
    # device = torch.device("cuda:1")
    # torch.cuda.set_device(device)
    # cfg.use_pde_loss = True

    # for method in [
    #                 "uniform", "fixed",
    #                 "active_greedy",
    #                 "active_cl",
    #                 "active_cl_replay",
    #                 "active_cl_replay_regularize"
    #                 ]:
    #     times = 3
    #     train = False
    #     test = True
    #     post_process = True
    #     run_Allen_Cahn(method, times, train, test, post_process)
    #
    # result_to_table()

    # UNI
    # 0.007177576278962837, 0.10993490102624347, 0.4398703482564956, 0.1979602820816957
    # FIX
    # 0.06347862032175727, 0.2426408108816248, 0.6033140699516418, 0.728493030973178
    # RAN
    # 0.005319569327236536, 0.07781767395776103,M0.2424956732115895, 0.1391812123760594
    # AG
    # 0.02494156317871832, 0.14467504429367586, 0.4794196893933094, 0.355989846306726
    # AC
    # 0.0010819022598290802, 0.04155796253038654, 0.13795951257793587, 0.05767456514632251
    # ACR
    # 0.00022567247252359412, 0.019981420047017355, 0.07001381435486463, 0.017438500874628643
    # ACR2
    # reg: 0.0001 0.00022024457798857774, 0.01841326041292204, 0.06944863860156768, 0.021904847094697113
    # reg: 0.001 0.00020538134878170627, 0.017896441934658617, 0.06619698941854979, 0.02647368698825614
    # reg: 0.01 0.0002733805322518748, 0.020712681649999096, 0.07649394168903328, 0.02521693593087431

    # Allen_Cahn_finetune()

    # plot_loss_curve()
    plot_error_distribution()
