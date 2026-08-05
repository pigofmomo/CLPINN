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
    configure_scattered_scalar_monitor,
)
from cl_pinn.paths import case_data_path
from cl_pinn.visualization import plot_scalar_triptych
import matplotlib.pyplot as plt
import numpy as np
import os
import json
from scipy.interpolate import griddata

def gen_testdata(mu1, mu2, k, A):
    file_name = case_data_path(
        "poisson",
        "poisson2d_%.2e_%.2e_%.2e_%.2e.txt" % (mu1, mu2, k, A),
    )
    data = np.loadtxt(file_name, comments="%", encoding='utf-8').astype(cfg.real(np))

    return data

def pde(x, u):

    mu1 = x[:, 2:3]
    mu2 = x[:, 3:4]
    k = x[:, 4:5]
    A = x[:, 5:6]

    u_xx = dde.grad.hessian(u, x, i=0, j=0)
    u_yy = dde.grad.hessian(u, x, i=1, j=1)

    def f(xy):
        x, y = xy[:, 0:1], xy[:, 1:2]
        return A * (mu1 ** 2 + x ** 2 + mu2 ** 2 + y ** 2) \
               * torch.sin(mu1 * torch.pi * x) * torch.sin(mu2 * torch.pi * y)

    return -(u_xx + u_yy) + k ** 2 * u - f(x)

def input_transform(range, bias):
    def input_norm(X):
        X_norm = X.clone()
        X_norm[:, 0] = (X[:, 0] - bias[0]) / range[0]
        X_norm[:, 1] = (X[:, 1] - bias[1]) / range[1]
        X_norm[:, 2] = (X[:, 2] - bias[2]) / range[2]
        X_norm[:, 3] = (X[:, 3] - bias[3]) / range[3]
        X_norm[:, 4] = (X[:, 4] - bias[4]) / range[4]
        X_norm[:, 5] = (X[:, 5] - bias[5]) / range[5]
        return X_norm
    return input_norm

def output_transform(x, y):
    return (x[:, 0:1]**2 - 1) * (x[:, 1:2]**2 - 1) * y + 0.2

def get_model(config, x_params_fixed=None, param_selected_strategy='uniform', max_replay_num_params=None):

    bbox = [-1, 1, -1, 1]
    geom = dde.geometry.Rectangle(xmin=[bbox[0], bbox[2]], xmax=[bbox[1], bbox[3]])

    paramdomain = dde.geometry.ParameterND([1.0, 3.0, 5.0, 5.0], [2.0, 4.0, 10.0, 15.0])
    mu1_grid_points = np.linspace(1.0, 2.0, 6)[:, np.newaxis]
    mu2_grid_points = np.linspace(3.0, 4.0, 6)[:, np.newaxis]
    k_grid_points = np.linspace(5.0, 10.0, 6)[:, np.newaxis]
    A_grid_points = np.linspace(5.0, 15.0, 6)[:, np.newaxis]
    paramdomain.set_grid_points(np.around(mu1_grid_points, decimals=4), np.around(mu2_grid_points, decimals=4), np.around(k_grid_points, decimals=4), np.around(A_grid_points, decimals=4))

    # corner = paramdomain.get_corner_points()
    # print("corner points: ", corner)
    # random_points = paramdomain.random_grid_points(16)
    # print("random points: ", random_points)
    # uniform_points = paramdomain.uniform_grid_points(16)
    # print("uniform points: ", uniform_points)

    num_domain = config["num_domain"]
    num_params = config["num_params"]

    data = dde.data.ParamPDE(
        geom, paramdomain, pde, [], num_domain=num_domain, num_params=num_params,
        train_distribution="uniform",
        x_params_fixed=x_params_fixed, param_select_strategy=param_selected_strategy,
        max_replay_num_params=max_replay_num_params
    )
    configure_replay_sampling(data, config.get("replay_sample_mode", "legacy_sparse"))

    if "regularize" in config and config["regularize"]:
        net = dde.nn.ParamFNN(config["layers"], "sin", "Glorot normal")
    else:
        net = dde.nn.FNN([6] + config["layers"] + [1], "sin", "Glorot normal")

    net.apply_output_transform(output_transform)
    input_norm = input_transform([1.0, 1.0, 0.5, 0.5, 2.5, 5.0], [0.0, 0.0, 1.5, 3.5, 7.5, 10.0])
    net.apply_feature_transform(input_norm)

    # num_net_parameters = net.num_trainable_parameters()
    # print("Number of trainable parameters in the network: ", num_net_parameters)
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

    def load_monitor_truth(parameter):
        values = gen_testdata(*map(float, parameter))
        return values[:, :2], values[:, 2]

    configure_scattered_scalar_monitor(
        config,
        model,
        save_path,
        parameter_grid=model.data.paramdomain.grid_points,
        parameter_names=("mu1", "mu2", "k", "A"),
        truth_loader=load_monitor_truth,
        source="data/cases/poisson/poisson2d_*.txt",
        default_parameter_count=16,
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

    x = np.linspace(-1.0, 1.0, 100)
    y = np.linspace(-1.0, 1.0, 100)
    xx, yy = np.meshgrid(x, y)
    X_star = np.hstack((xx.flatten()[:, None], yy.flatten()[:, None]))

    # mu1_grid_points = np.array([1.0, 1.6, 2.0])[:, np.newaxis]
    # mu2_grid_points = np.array([3.0, 3.6, 4.0])[:, np.newaxis]
    # k_grid_points = np.array([5.0, 7.0, 9.0, 10.0])[:, np.newaxis]
    # A_grid_points = np.array([5.0, 9.0, 11.0, 15.0])[:, np.newaxis]
    # params = np.array(np.meshgrid(mu1_grid_points, mu2_grid_points, k_grid_points, A_grid_points)).T.reshape(-1, 4)
    params = model.data.paramdomain.grid_points

    mu1_visual = np.array([1.0, 2.0])[:, np.newaxis]
    mu2_visual = np.array([3.0, 4.0])[:, np.newaxis]
    k_visual = np.array([5.0, 10.0])[:, np.newaxis]
    A_visual = np.array([5.0, 15.0])[:, np.newaxis]
    params_visual = np.array(np.meshgrid(mu1_visual, mu2_visual, k_visual, A_visual)).T.reshape(-1, 4)

    metric_list = ["mse", "l2 relative error", "max absolute error"]
    test_errors = []

    for i in range(params.shape[0]):
        param = params[i, :]

        errors, Y_pred_grid, Y_true_grid = evaluate_param(model, param, metric_list)
        test_errors.append(errors)

        if plot and param.tolist() in params_visual.tolist():

            plot_param(Y_pred_grid, Y_true_grid, model_dir, param)


    test_errors = np.array(test_errors)
    mean_errors = np.hstack((np.nan, np.nan, np.nan, np.nan, np.mean(test_errors[:, 4:], axis=0)))
    test_errors = np.vstack((test_errors, mean_errors))
    np.savetxt(model_dir + "/test_errors.txt", test_errors, header="mu1 mu2 k A " + " ".join(metric_list) + " mean_residue")
    if plot:
        plt.show()

def evaluate_param(model, param, metric_list):
    x = np.linspace(-1.0, 1.0, 100)
    y = np.linspace(-1.0, 1.0, 100)
    xx, yy = np.meshgrid(x, y)
    X_star = np.hstack((xx.flatten()[:, None], yy.flatten()[:, None]))

    Param = np.ones((X_star.shape[0], 1)) * param
    X_corrds_with_param = np.hstack((X_star, Param))
    Y_pred = model.predict(X_corrds_with_param)
    Y_pred_grid = Y_pred.reshape(xx.shape)

    mu1 = param[0].astype(float)
    mu2 = param[1].astype(float)
    k = param[2].astype(float)
    A = param[3].astype(float)

    datapath = case_data_path(
        "poisson",
        "poisson2d_%.2e_%.2e_%.2e_%.2e.txt" % (mu1, mu2, k, A),
    )
    data = np.loadtxt(datapath, comments="%", encoding='utf-8').astype(cfg.real(np))
    Y_true = griddata(data[:, 0:2], data[:, 2], X_star, method='cubic')
    Y_true_grid = Y_true.reshape(xx.shape)

    f = model.predict(X_corrds_with_param, operator=pde)
    mean_residue = np.mean(np.absolute(f))
    errors = []
    for metric in metric_list:
        # mse = dde.metrics.get("MSE")
        metric_fn = dde.metrics.get(metric)
        errors.append(metric_fn(Y_true_grid, Y_pred_grid).astype(float))

    print(f"poisson2d param : {param}" + f"  errors: {errors}" + f"  mean residue: {mean_residue}")

    errors = param.tolist() + errors + [mean_residue]
    return errors, Y_pred_grid, Y_true_grid

def plot_param(Y_pred_grid, Y_true_grid, model_dir, param, pic_tile=""):
    mu1 = param[0].astype(float)
    mu2 = param[1].astype(float)
    k = param[2].astype(float)
    A = param[3].astype(float)

    extent = (-1.0, 1.0, -1.0, 1.0)
    plot_scalar_triptych(
        Y_pred_grid,
        Y_true_grid,
        extent=extent,
        output_path=(
            model_dir
            + pic_tile
            + f"Poisson2d_mu1={mu1}_mu2={mu2}_k={k}_A={A}"
        ),
        figure_title=(
            rf"Poisson--Boltzmann equation ($\mu_1={mu1:g}$, $\mu_2={mu2:g}$, "
            rf"$k={k:g}$, $A={A:g}$)"
        ),
        x_label=r"$x$",
        y_label=r"$y$",
    )

# def Poisson2d_loss_weight(x_params):
#     loss_weight = np.ones(x_params.shape[0], dtype=cfg.real(np))
#     return loss_weight

def run_Poisson2d(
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

    config = {"num_domain": 5000, "num_params": 80,
              "layers": [30] * 5, "adam_iterations": 20000, "lbfgs_iterations": 20000}

    x_params_fixed = None
    max_replay_num_params = None
    reviewer_weight_only = False

    if method == "uniform":
        config["num_params"] = 81
        model_dir = "./multi_params/uniform/"
        param_select_strategy = "uniform"
        random_seeds = [0, 1, 2]
    elif method == "fixed":
        model_dir = "./multi_params/fixed/"
        param_select_strategy = "fixed"
        mu1_fixed = np.array([1.0, 2.0])
        mu2_fixed = np.array([3.0, 4.0])
        k_fixed = np.array([5.0, 7.0, 9.0, 10.0])
        A_fixed = np.array([5.0, 7.0, 11.0, 13.0, 15.0])
        # mu1_fixed = np.array([1.0])
        # mu2_fixed = np.array([3.0])
        # k_fixed = np.array([5.0])
        # A_fixed = np.array([5.0])
        x_params_fixed = np.array(np.meshgrid(mu1_fixed, mu2_fixed, k_fixed, A_fixed)).T.reshape(-1, 4)
        random_seeds = [0, 1, 2]
    elif method == "fixed_weighted":
        model_dir = "./multi_params/fixed_weighted/"
        param_select_strategy = "fixed"
        mu1_fixed = np.array([1.0, 2.0])
        mu2_fixed = np.array([3.0, 4.0])
        k_fixed = np.array([5.0, 7.0, 9.0, 10.0])
        A_fixed = np.array([5.0, 7.0, 11.0, 13.0, 15.0])
        x_params_fixed = np.array(
            np.meshgrid(mu1_fixed, mu2_fixed, k_fixed, A_fixed)
        ).T.reshape(-1, 4)
        config["adam_iterations"] = 40000
        config["resample_every"] = 500
        config["reviewer_ablation"] = "weight_only_fixed_set"
        reviewer_weight_only = True
        cfg.bayesian_n_iter = 50
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [1.0, 1.0, 1.0, 1.0]
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        random_seeds = [0, 1, 2]
    # elif method == "fixed_random":
    #     model_dir = "./multi_params/fixed_random/"
    #     param_select_strategy = "fixed_random"
    #     mu1_fixed = np.array([1.0, 2.0])
    #     mu2_fixed = np.array([3.0, 4.0])
    #     k_fixed = np.array([5.0, 10.0])
    #     A_fixed = np.array([5.0, 15.0])
    #     x_params_fixed = np.array(np.meshgrid(mu1_fixed, mu2_fixed, k_fixed, A_fixed)).T.reshape(-1, 4)

    elif method == "active_greedy":
        model_dir = "./multi_params/active_greedy/"
        param_select_strategy = "active_greedy"
        config["adam_iterations"] = 40000
        config["resample_every"] = 500
        random_seeds = [0, 1, 2]
    # elif method == "active_greedy_replay":
    #     model_dir = "./multi_params/active_greedy_replay/"
    #     param_select_strategy = "active_greedy_replay"
    #     config["adam_iterations"] = 40000
    #     config["resample_every"] = 250
    #     max_replay_num_params = 160
    # elif method == "active_greedy_regularize":
    #     model_dir = "./multi_params/active_greedy_regularize/"
    #     param_select_strategy = "active_greedy"
    #     config["adam_iterations"] = 40000
    #     config["resample_every"] = 500
    #     config["layers"] = [[[2, 30], [4, 30]], 30, 30, 30, 30, 1]
    #     config["regularize"] = 0.001
    # elif method == "active_greedy_replay_regularize":
    #     model_dir = "./multi_params/active_greedy_replay_regularize/"
    #     param_select_strategy = "active_greedy_replay"
    #     config["adam_iterations"] = 40000
    #     config["resample_every"] = 250
    #     max_replay_num_params = 160
    #     config["layers"] = [[[2, 30], [4, 30]], 30, 30, 30, 30, 1]
    #     config["regularize"] = 0.001

    elif method == "active_cl":
        cfg.bayesian_n_iter = 50
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [1.0, 1.0, 1.0, 1.0]
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        model_dir = "./multi_params/active_cl/"
        param_select_strategy = "active_cl"
        config["adam_iterations"] = 40000
        config["resample_every"] = 500
        random_seeds = [0, 1, 2]
    elif method == "active_cl_replay":
        cfg.bayesian_n_iter = 50
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [1.0, 1.0, 1.0, 1.0]
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        model_dir = "./multi_params/active_cl_replay/"
        param_select_strategy = "active_cl_replay"
        config["adam_iterations"] = 40000
        config["resample_every"] = 250
        max_replay_num_params = 160
        random_seeds = [0, 1, 2]
    # elif method == "active_cl_regularize":
    #     model_dir = "./multi_params/active_cl_regularize/"
    #     param_select_strategy = "active_cl"
    #     config["resample_every"] = 2000
    #     config["layers"] = [[[2, 50], [2, 50]], 50, 50, 50, 1]
    #     config["regularize"] = 0.001
    elif method == "active_cl_replay_regularize":
        cfg.bayesian_n_iter = 50
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [1.0, 1.0, 1.0, 1.0]
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        model_dir = "./multi_params/active_cl_replay_regularize/"
        param_select_strategy = "active_cl_replay"
        config["adam_iterations"] = 40000
        config["resample_every"] = 250
        max_replay_num_params = 160
        config["layers"] = [[[2, 30], [4, 30]], 30, 30, 30, 30, 1]
        configure_acr2_defaults(config, 0.001)
        random_seeds = [0, 1, 2]
    else:
        raise ValueError("method not found")


    # 显式调参覆盖；不传时保持论文默认配置。
    if config_overrides:
        allowed_overrides = {
            "num_domain", "num_params", "layers", "adam_iterations",
            "lbfgs_iterations", "resample_every", "regularize",
            "optimizer_regularize_param",
            "optimizer_regularize_adam_only",
            "freeze_parameter_branch_lbfgs", "replay_sample_mode",
        } | MONITOR_CONFIG_KEYS
        unknown = set(config_overrides) - allowed_overrides
        if unknown:
            raise ValueError(f"Unsupported Poisson config overrides: {sorted(unknown)}")
        config.update(config_overrides)
    if max_replay_num_params_override is not None:
        max_replay_num_params = int(max_replay_num_params_override)

    if search_overrides:
        if not (param_select_strategy.startswith("active_cl") or reviewer_weight_only):
            raise ValueError("Poisson search overrides only support active_cl methods")
        allowed_search_overrides = {
            "bayesian_kappa", "bayesian_length_scale", "bayesian_n_iter",
            "bayesian_proposal_mode", "bayesian_diversity_strength",
            "bayesian_diversity_radius", "bayesian_grid_coverage_weight",
            "coverage_include_corners", "loss_transform_policy",
            "bayesian_use_observed_selected_loss", "replay_explore_first",
            "exp_coeff", "exp_coeff_dynamic", "apply_training_balance",
            "apply_search_balance", "use_pde_loss",
        }
        unknown = set(search_overrides) - allowed_search_overrides
        if unknown:
            raise ValueError(f"Unsupported Poisson search overrides: {sorted(unknown)}")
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
        apply_weighting_switches(
            apply_training_balance=search_overrides.get(
                "apply_training_balance"
            ),
            apply_search_balance=search_overrides.get("apply_search_balance"),
            # Poisson 的既有训练参数先验是常数 1，没有额外函数形式。
            training_weight_func=None,
            search_weight_func=None,
        )
        config["search_tuning"] = dict(search_overrides)

    selected_runs = range(times) if run_indices is None else run_indices
    for i in selected_runs:
        if random_seeds is not None:
            if random_seeds[i] == None:
                continue
            cfg.random_seed = random_seeds[i]
            cfg.set_random_seed(cfg.random_seed)

        print(f"Start training Poisson2d, method:{method}")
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
                test_errors_list.append(test_errors[-1, 4:])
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
                   "active_cl",
                   "active_cl_replay",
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

    result_latex = "& Method & MSE($\\times10^{-4}$) & L2-rel($\\times10^{-2}$) & Res-PDE($\\times10^{0}$)\n"
    for method in method_list:
        model_dir = f"./multi_params/{method}/"
        with open(model_dir + "summarize_result.json", "r") as f:
            summarize_result = json.load(f)

        mse = "{:.3f}".format(summarize_result["test_error"][0][0] / 1e-4) + "\pm" + "{:.3f}".format(
            summarize_result["test_error"][1][0] / 1e-4)
        l2_rel = "{:.3f}".format(summarize_result["test_error"][0][1] / 1e-2) + "\pm" + "{:.3f}".format(
            summarize_result["test_error"][1][1] / 1e-2)
        pde_res = "{:.3f}".format(summarize_result["test_error"][0][3]) + "\pm" + "{:.3f}".format(
            summarize_result["test_error"][1][3])
        result_latex += f"&   {method}   &   ${mse}$   &   ${l2_rel}$   &   ${pde_res}$ \n"

    print(result_latex)
    with open("./multi_params/result_latex.txt", "w") as f:
        f.write(result_latex)

def Poisson2d_finetune():
    cfg.set_random_seed(0)
    config = {"num_domain": 5000, "num_params": 80,
              "layers": [30] * 5, "adam_iterations": 20000, "lbfgs_iterations": 20000}

    pretrain_model_dir = os.getcwd() + "/multi_params/active_cl_replay/run_0_seed_0/model-2024-09-07-14-33.pt"
    finetune_layers_sizes = [30, 20, 1]
    finetune_param = np.array([2.0, 4.0, 10.0, 15.0])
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
    model_dir = os.getcwd() + f"/multi_params/active_cl_replay/run_2_seed_2/"
    loss_file = model_dir + "/loss.dat"
    save_file = model_dir + "/loss_curve.png"
    legend = ["PDE loss"]
    plot_results.plot_loss_curve(loss_file, save_file, legend)

def plot_error_distribution():
    model_dir = os.getcwd() + f"/multi_params/active_cl_replay_regularize/run_2_seed_2/"
    loss_file = model_dir + "/test_errors.txt"
    save_file = model_dir
    params_select = [[1.0, 3.0], [1.0, 4.0], [2.0, 3.0], [2.0, 4.0]]
    param_name = ["$\\mu_1$", "$\\mu_1$", "$k$", "$A$"]
    metrics = [[4, "MSE"], [5, "L2 relative error"], [7, "PDE Residual"]]
    plot_results.plot_error_distribution4d(loss_file, save_file, param_name, params_select, metrics)

if __name__ == "__main__":

    # device = torch.device("cuda:1")
    # torch.cuda.set_device(device)

    # method = "active_greedy"
    # times = 2
    # random_seeds = [0, 1]
    # train = True
    # post_process = True
    # run_Poisson2d(method, times, random_seeds, train, post_process)

    # mse可以达到8e-5
    # for method in [
    #                 "uniform", "fixed",
    #                 "active_greedy",
    #                 "active_cl",
    #                 "active_cl_replay",
    #                 "active_cl_replay_regularize"]:
    #     times = 3
    #     train = False
    #     test = True
    #     post_process = True
    #     run_Poisson2d(method, times, train, test, post_process)
    #
    # result_to_table()
    #
    # record = torch.load("./multi_params/fixed_random/run_0_seed_0/active_search_recor
    # d-2024-08-19-15-33.pt")
    # pass

    # Poisson2d_finetune()

    plot_error_distribution()
    # plot_loss_curve()

    # method = "fixed"
    # run_Poisson2d(method, 1, True, True, True)
