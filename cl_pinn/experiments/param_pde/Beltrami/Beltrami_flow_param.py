import cl_pinn as dde
import cl_pinn.config as cfg
from cl_pinn.experiment_config import configure_model_from_global_config, record_runtime_config, reset_global_config
from cl_pinn.visualization import plot_field_comparison_grid
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
import json

def pde(x, u):

    Re = 1

    u_vel, v_vel, w_vel, p = u[:, 0:1], u[:, 1:2], u[:, 2:3], u[:, 3:4]

    u_vel_x = dde.grad.jacobian(u, x, i=0, j=0)
    u_vel_y = dde.grad.jacobian(u, x, i=0, j=1)
    u_vel_z = dde.grad.jacobian(u, x, i=0, j=2)
    u_vel_t = dde.grad.jacobian(u, x, i=0, j=3)
    u_vel_xx = dde.grad.hessian(u, x, component=0, i=0, j=0)
    u_vel_yy = dde.grad.hessian(u, x, component=0, i=1, j=1)
    u_vel_zz = dde.grad.hessian(u, x, component=0, i=2, j=2)

    v_vel_x = dde.grad.jacobian(u, x, i=1, j=0)
    v_vel_y = dde.grad.jacobian(u, x, i=1, j=1)
    v_vel_z = dde.grad.jacobian(u, x, i=1, j=2)
    v_vel_t = dde.grad.jacobian(u, x, i=1, j=3)
    v_vel_xx = dde.grad.hessian(u, x, component=1, i=0, j=0)
    v_vel_yy = dde.grad.hessian(u, x, component=1, i=1, j=1)
    v_vel_zz = dde.grad.hessian(u, x, component=1, i=2, j=2)

    w_vel_x = dde.grad.jacobian(u, x, i=2, j=0)
    w_vel_y = dde.grad.jacobian(u, x, i=2, j=1)
    w_vel_z = dde.grad.jacobian(u, x, i=2, j=2)
    w_vel_t = dde.grad.jacobian(u, x, i=2, j=3)
    w_vel_xx = dde.grad.hessian(u, x, component=2, i=0, j=0)
    w_vel_yy = dde.grad.hessian(u, x, component=2, i=1, j=1)
    w_vel_zz = dde.grad.hessian(u, x, component=2, i=2, j=2)

    p_x = dde.grad.jacobian(u, x, i=3, j=0)
    p_y = dde.grad.jacobian(u, x, i=3, j=1)
    p_z = dde.grad.jacobian(u, x, i=3, j=2)

    momentum_x = (
        u_vel_t
        + (u_vel * u_vel_x + v_vel * u_vel_y + w_vel * u_vel_z)
        + p_x
        - 1 / Re * (u_vel_xx + u_vel_yy + u_vel_zz)
    )
    momentum_y = (
        v_vel_t
        + (u_vel * v_vel_x + v_vel * v_vel_y + w_vel * v_vel_z)
        + p_y
        - 1 / Re * (v_vel_xx + v_vel_yy + v_vel_zz)
    )
    momentum_z = (
        w_vel_t
        + (u_vel * w_vel_x + v_vel * w_vel_y + w_vel * w_vel_z)
        + p_z
        - 1 / Re * (w_vel_xx + w_vel_yy + w_vel_zz)
    )
    continuity = u_vel_x + v_vel_y + w_vel_z

    return [momentum_x, momentum_y, momentum_z, continuity]

def u_func(x):
    a = x[:, 4:5]
    d = x[:, 5:6]
    return (
        -a
        * (
            np.exp(a * x[:, 0:1]) * np.sin(a * x[:, 1:2] + d * x[:, 2:3])
            + np.exp(a * x[:, 2:3]) * np.cos(a * x[:, 0:1] + d * x[:, 1:2])
        )
        * np.exp(-(d ** 2) * x[:, 3:4])
    )


def v_func(x):
    a = x[:, 4:5]
    d = x[:, 5:6]
    return (
        -a
        * (
            np.exp(a * x[:, 1:2]) * np.sin(a * x[:, 2:3] + d * x[:, 0:1])
            + np.exp(a * x[:, 0:1]) * np.cos(a * x[:, 1:2] + d * x[:, 2:3])
        )
        * np.exp(-(d ** 2) * x[:, 3:4])
    )


def w_func(x):
    a = x[:, 4:5]
    d = x[:, 5:6]
    return (
        -a
        * (
            np.exp(a * x[:, 2:3]) * np.sin(a * x[:, 0:1] + d * x[:, 1:2])
            + np.exp(a * x[:, 1:2]) * np.cos(a * x[:, 2:3] + d * x[:, 0:1])
        )
        * np.exp(-(d ** 2) * x[:, 3:4])
    )


def p_func(x):
    a = x[:, 4:5]
    d = x[:, 5:6]
    return (
        -0.5
        * a ** 2
        * (
            np.exp(2 * a * x[:, 0:1])
            + np.exp(2 * a * x[:, 1:2])
            + np.exp(2 * a * x[:, 2:3])
            + 2
            * np.sin(a * x[:, 0:1] + d * x[:, 1:2])
            * np.cos(a * x[:, 2:3] + d * x[:, 0:1])
            * np.exp(a * (x[:, 1:2] + x[:, 2:3]))
            + 2
            * np.sin(a * x[:, 1:2] + d * x[:, 2:3])
            * np.cos(a * x[:, 0:1] + d * x[:, 1:2])
            * np.exp(a * (x[:, 2:3] + x[:, 0:1]))
            + 2
            * np.sin(a * x[:, 2:3] + d * x[:, 0:1])
            * np.cos(a * x[:, 1:2] + d * x[:, 2:3])
            * np.exp(a * (x[:, 0:1] + x[:, 1:2]))
        )
        * np.exp(-2 * d ** 2 * x[:, 3:4])
    )

def get_model(config, x_params_fixed=None, param_selected_strategy='uniform', max_replay_num_params=None):

    spatial_domain = dde.geometry.Cuboid(xmin=[-1, -1, -1], xmax=[1, 1, 1])
    temporal_domain = dde.geometry.TimeDomain(0, 1)
    spatio_temporal_domain = dde.geometry.GeometryXTime(spatial_domain, temporal_domain)

    paramdomain = dde.geometry.Parameter2D([0.1, -1.], [1., 1.])
    a_grid_points = np.linspace(0.1, 1.0, 10)[:, np.newaxis].astype(cfg.real(np))
    d_grid_points = np.linspace(-1., 1., 11)[:, np.newaxis].astype(cfg.real(np))
    paramdomain.set_grid_points(np.around(a_grid_points, decimals=4), np.around(d_grid_points, decimals=4))

    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    num_initial = config["num_initial"]
    num_params = config["num_params"]

    boundary_condition_u = dde.icbc.DirichletBC(
        spatio_temporal_domain, u_func, lambda _, on_boundary: on_boundary, component=0
    )
    boundary_condition_v = dde.icbc.DirichletBC(
        spatio_temporal_domain, v_func, lambda _, on_boundary: on_boundary, component=1
    )
    boundary_condition_w = dde.icbc.DirichletBC(
        spatio_temporal_domain, w_func, lambda _, on_boundary: on_boundary, component=2
    )

    initial_condition_u = dde.icbc.IC(
        spatio_temporal_domain, u_func, lambda _, on_initial: on_initial, component=0
    )
    initial_condition_v = dde.icbc.IC(
        spatio_temporal_domain, v_func, lambda _, on_initial: on_initial, component=1
    )
    initial_condition_w = dde.icbc.IC(
        spatio_temporal_domain, w_func, lambda _, on_initial: on_initial, component=2
    )

    data = dde.data.ParamTimePDE(
        spatio_temporal_domain,
        paramdomain,
        pde,
        [
            boundary_condition_u,
            boundary_condition_v,
            boundary_condition_w,
            initial_condition_u,
            initial_condition_v,
            initial_condition_w,
        ],
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=num_initial,
        num_params=num_params,
        # solution=[],
        train_distribution="uniform",
        x_params_fixed=x_params_fixed,
        param_select_strategy=param_selected_strategy,
        max_replay_num_params=max_replay_num_params
    )
    if "regularize" in config and config["regularize"]:
        net = dde.nn.ParamFNN(
            config["layers"], "sin", "Glorot normal", dtype=torch.float32
        )
    else:
        net = dde.nn.FNN(
            [6] + config["layers"] + [4],
            "sin",
            "Glorot normal",
            dtype=torch.float32,
        )

    model = dde.ParamModel(data, net)
    configure_model_from_global_config(model)

    return model

def train_model(config, model, save_path, resample_every=None, regularize_param=None):
    model.configure_recording(save_path, config)
    if 'resample_every' in config:
        resample_every = config['resample_every']

    # 4 pde + 3 bc + 3 ic
    model.compile("adam", lr=0.001, loss_weights=[1, 1, 1, 1, 100, 100, 100, 100, 100, 100], regularize_param=regularize_param)
    losshistory, train_state = model.train(iterations=config["adam_iterations"], resample_every=resample_every, display_every=500)
    train_time_adam = model.get_time_cost()

    model.compile("L-BFGS-B", loss_weights=[1, 1, 1, 1, 100, 100, 100, 100, 100, 100], regularize_param=regularize_param)
    losshistory, train_state = model.train(iterations=config["lbfgs_iterations"], resample_every=resample_every, display_every=500)
    train_time_lbfgs = model.get_time_cost()

    if not os.path.exists(save_path):
        os.mkdir(save_path)
    model.save(save_path)

    config["train_time_adam"] = train_time_adam
    config["train_time_lbfgs"] = train_time_lbfgs

    # device_properties = torch.cuda.get_device_properties(0)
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

    params = model.data.paramdomain.grid_points.astype(cfg.real(np))

    a_grid_points = np.array([0.1, 1.0])[:, np.newaxis].astype(cfg.real(np))
    d_grid_points = np.array([-1.0, 0.0, 1.0])[:, np.newaxis].astype(cfg.real(np))
    params_visual = np.array(np.meshgrid(a_grid_points, d_grid_points)).T.reshape(-1, 2)

    metric_list = ["mse", "l2 relative error"]
    test_errors = []

    for i in range(params.shape[0]):
        param = params[i, :]
        errors = evaluate_param(model, param, metric_list)
        # u_pred_0, v_pred_0, w_pred_0, u_exact_0, v_exact_0, w_exact_0, \
        #         u_pred_1, v_pred_1, w_pred_1, u_exact_1, v_exact_1,w_exact_1

        test_errors.append(errors)

        if plot and param.tolist() in params_visual.tolist():
            plot_param(model, model_dir, param)

    test_errors = np.array(test_errors)
    mean_errors = np.hstack((np.nan, np.nan, np.mean(test_errors[:, 2:], axis=0)))
    test_errors = np.vstack((test_errors, mean_errors))

    header = "param" + "   "
    header += "mse_u0   mse_v0   mse_w0   mse_u1   mse_v1   mse_w1   "
    header += "l2_rel_u0   l2_rel_v0   l2_rel_w0   l2_rel_u1   l2_rel_v1   l2_rel_w1   "
    header += "res0   res1"

    np.savetxt(model_dir + "/test_errors.txt", test_errors, header=header)
    if plot:
        plt.show()

def evaluate_param(model, param, metric_list):
    x, y, z = np.meshgrid(
        np.linspace(-1, 1, 10), np.linspace(-1, 1, 10), np.linspace(-1, 1, 10)
    )
    X = np.vstack((np.ravel(x), np.ravel(y), np.ravel(z))).T
    t_0 = np.zeros(1000).reshape(1000, 1)
    t_1 = np.ones(1000).reshape(1000, 1)
    X_0 = np.hstack((X, t_0))
    X_1 = np.hstack((X, t_1))

    Param = np.ones((X_0.shape[0], 1)) * param
    X_corrds_with_param_0 = np.hstack((X_0, Param))
    X_corrds_with_param_1 = np.hstack((X_1, Param))

    output_0 = model.predict(X_corrds_with_param_0)
    output_1 = model.predict(X_corrds_with_param_1)

    u_pred_0 = output_0[:, 0].reshape(-1)
    v_pred_0 = output_0[:, 1].reshape(-1)
    w_pred_0 = output_0[:, 2].reshape(-1)

    u_exact_0 = u_func(X_corrds_with_param_0).reshape(-1)
    v_exact_0 = v_func(X_corrds_with_param_0).reshape(-1)
    w_exact_0 = w_func(X_corrds_with_param_0).reshape(-1)

    u_pred_1 = output_1[:, 0].reshape(-1)
    v_pred_1 = output_1[:, 1].reshape(-1)
    w_pred_1 = output_1[:, 2].reshape(-1)

    u_exact_1 = u_func(X_corrds_with_param_1).reshape(-1)
    v_exact_1 = v_func(X_corrds_with_param_1).reshape(-1)
    w_exact_1 = w_func(X_corrds_with_param_1).reshape(-1)

    f_0 = model.predict(X_corrds_with_param_0, operator=pde)
    f_1 = model.predict(X_corrds_with_param_1, operator=pde)
    residual_0 = np.mean(np.absolute(f_0))
    residual_1 = np.mean(np.absolute(f_1))

    errors = []
    print(f"Beltrami flow a d: {param}")
    for metric in metric_list:
        error_func = dde.metrics.get(metric)
        difference_u_0 = error_func(u_exact_0, u_pred_0).astype(float)
        difference_v_0 = error_func(v_exact_0, v_pred_0).astype(float)
        difference_w_0 = error_func(w_exact_0, w_pred_0).astype(float)
        difference_u_1 = error_func(u_exact_1, u_pred_1).astype(float)
        difference_v_1 = error_func(v_exact_1, v_pred_1).astype(float)
        difference_w_1 = error_func(w_exact_1, w_pred_1).astype(float)
        error_metric = [difference_u_0, difference_v_0, difference_w_0, difference_u_1, difference_v_1, difference_w_1]
        errors = errors + error_metric
        print('[u0 v0 w0 u1 v1 w1]  ' + metric + ": ", error_metric)

    residual = [residual_0, residual_1]
    print("Residual: ", residual)
    errors = param.tolist() + errors + residual
    return errors

def plot_param(model, model_dir, param, pic_tile=""):
    x = np.linspace(-1.0, 1.0, 100)
    y = np.linspace(-1.0, 1.0, 100)

    t_slice = 1.0
    z_slice = 0.0

    X, Y = np.meshgrid(x, y)
    Z = np.ones_like(X) * z_slice
    T = np.ones_like(X) * t_slice

    X_star = np.hstack((X.flatten()[:, None], Y.flatten()[:, None], Z.flatten()[:, None], T.flatten()[:, None]))
    Param = np.ones((X_star.shape[0], 1)) * param
    X_star = np.hstack((X_star, Param))

    U_star = u_func(X_star)
    V_star = v_func(X_star)
    W_star = w_func(X_star)

    U_grid = U_star.reshape(X.shape)
    V_grid = V_star.reshape(X.shape)
    W_grid = W_star.reshape(X.shape)

    predict = model.predict(X_star)

    U_grid_predict = predict[:, 0].reshape(X.shape)
    V_grid_predict = predict[:, 1].reshape(X.shape)
    W_grid_predict = predict[:, 2].reshape(X.shape)

    extent = (-1.0, 1.0, -1.0, 1.0)
    plot_field_comparison_grid(
        (U_grid_predict, V_grid_predict, W_grid_predict),
        (U_grid, V_grid, W_grid),
        component_labels=(r"$u$", r"$v$", r"$w$"),
        extent=extent,
        output_path=(
            model_dir
            + pic_tile
            + f"Beltrami_a={float(param[0]):.3g}_d={float(param[1]):.3g}"
            + f"_t={t_slice:.2f}_z={z_slice:.2f}"
        ),
        figure_title=(
            rf"Beltrami flow ($a={float(param[0]):.3g}$, "
            rf"$d={float(param[1]):.3g}$, $t={t_slice:.2f}$, $z={z_slice:.2f}$)"
        ),
    )

# a in [0.1, 1], d in [-1, 1]
# a 越大，值越大，变化越剧烈， exp(a) in [1, e], 大的a权重小
# d 绝对值越大，收敛越快，值越小, exp(abs(d)) in [1, e]，绝对值大的d权重大
def Beltrami_loss_weight(x_params):
    loss_weight = np.ones(x_params.shape[0], dtype=cfg.real(np))
    loss_weight = loss_weight * np.exp( (- x_params[:, 0] + np.abs(x_params[:, 1])) * 0.5)
    return loss_weight

def Beltrami_active_search_func(loss, param):
    loss_transformed = loss * np.exp( (- float(param[0]) + abs(float(param[1])) ) * 0.5 )
    return loss_transformed.astype(float)

def run_Beltrami_flow(method, times=1, train=False, test=True, post_process=False):
    reset_global_config()
    cfg.set_default_float("float32")
    config = {"num_domain": 8000, "num_boundary": 1000, "num_initial": 1000, "num_params": 16,
              "layers": [50] * 6, "adam_iterations": 20000, "lbfgs_iterations": 20000}
    x_params_fixed = None
    max_replay_num_params = None

    if method == "uniform":
        model_dir = "./multi_params/uniform/"
        param_select_strategy = "uniform"
        # random_seeds = [0, 1, 2]
        random_seeds = [0, 1, 2]
    elif method == "fixed":
        model_dir = "./multi_params/fixed/"
        param_select_strategy = "fixed"
        a_fixed = np.array([0.1, 0.5, 1.0])
        d_fixed = np.array([-1., 0., 1.])
        x_params_fixed = np.array(np.meshgrid(a_fixed, d_fixed)).T.reshape(-1, 2).astype(cfg.real(np))
        # random_seeds = [0, 1, 2]
        random_seeds = [0, 1, 2]
    elif method == "fixed_random":
        model_dir = "./multi_params/fixed_random/"
        param_select_strategy = "fixed_random"
        a_fixed = np.array([0.1, 1.0])
        d_fixed = np.array([-1., 1.])
        x_params_fixed = np.array(np.meshgrid(a_fixed, d_fixed)).T.reshape(-1, 2).astype(cfg.real(np))
        # random_seeds = [0, 1, 2]
        random_seeds = [0, 1, 2]

    elif method == "active_greedy":
        model_dir = "./multi_params/active_greedy/"
        param_select_strategy = "active_greedy"
        config["resample_every"] = 2000
        # random_seeds = [0, 1, 2]
        random_seeds = [None, 1, 2]
    elif method == "active_greedy_replay":
        model_dir = "./multi_params/active_greedy_replay/"
        param_select_strategy = "active_greedy_replay"
        config["resample_every"] = 1000
        max_replay_num_params = 18
        # random_seeds = [0, 1, 2]
        random_seeds = [0, 1, 2]
    # elif method == "active_greedy_regularize":
    #     model_dir = "./multi_params/active_greedy_regularize/"
    #     param_select_strategy = "active_greedy"
    #     config["resample_every"] = 2000
    #     config["layers"] = [[[4, 50], [2, 50]], 50, 50, 50, 50, 50, 4]
    #     config["regularize"] = 0.01
    #     random_seeds = [0, 1, 2]
    elif method == "active_greedy_replay_regularize":
        model_dir = "./multi_params/active_greedy_replay_regularize/"
        param_select_strategy = "active_greedy_replay"
        config["resample_every"] = 1000
        max_replay_num_params = 18
        config["layers"] = [[[4, 50], [2, 50]], 50, 50, 50, 50, 50, 4]
        config["regularize"] = 0.01
        # random_seeds = [0, 1, 2]
        random_seeds = [0, None, None]

    elif method == "active_cl":
        cfg.bayesian_n_iter = 20
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [1.0, 1.0]
        cfg.loss_weight_func = Beltrami_loss_weight
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        model_dir = "./multi_params/active_cl/"
        param_select_strategy = "active_cl"
        config["resample_every"] = 2000
        random_seeds = [0, 1, 2]

    elif method == "active_cl_replay":
        cfg.bayesian_n_iter = 20
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [1.0, 1.0]
        cfg.loss_weight_func = Beltrami_loss_weight
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        cfg.active_search_func = Beltrami_active_search_func
        model_dir = "./multi_params/active_cl_replay/"
        param_select_strategy = "active_cl_replay"
        config["resample_every"] = 1000
        config["adam_iterations"] = 40000
        max_replay_num_params = 32
        random_seeds = [0, 1, 2]
    # elif method == "active_cl_regularize":
    #     model_dir = "./multi_params/active_cl_regularize/"
    #     param_select_strategy = "active_cl"
    #     config["resample_every"] = 1000
    #     config["layers"] = [[[4, 50], [2, 50]], 50, 50, 50, 50, 50, 4]
    #     config["regularize"] = 0.001
    elif method == "active_cl_replay_regularize":
        cfg.bayesian_n_iter = 20
        cfg.bayesian_kappa = 5
        cfg.bayesian_length_scale = [1.0, 1.0]
        cfg.loss_weight_func = Beltrami_loss_weight
        cfg.exp_coeff = 1
        cfg.exp_coeff_dynamic = -1
        cfg.active_search_func = Beltrami_active_search_func
        model_dir = "./multi_params/active_cl_replay_regularize/"
        param_select_strategy = "active_cl_replay"
        max_replay_num_params = 18
        config["layers"] = [[[4, 50], [2, 50]], 50, 50, 50, 50, 50, 4]
        config["regularize"] = 0.001
        random_seeds = [0, 1, 2]
    else:
        raise ValueError("method not found")


    for i in range(times):
        if random_seeds is not None:
            if random_seeds[i] == None:
                continue
            cfg.random_seed = random_seeds[i]
            cfg.set_random_seed(cfg.random_seed)

        print(f"Start training Beltrami flow, method:{method}")
        print("run: ", i, " random seed: ", cfg.random_seed)

        model = get_model(config, x_params_fixed=x_params_fixed, param_selected_strategy=param_select_strategy,
                          max_replay_num_params=max_replay_num_params)
        model_dir_run = model_dir + f"run_{i}_seed_{cfg.random_seed}/"
        if not os.path.exists(model_dir_run):
            os.makedirs(model_dir_run)
        if train:
            train_model(config, model, save_path=model_dir_run)
        if test:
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
                   "fixed_random", "active_greedy",
                   "active_greedy_replay", "active_greedy_regularize",
                   "active_greedy_replay_regularize",
                   "active_cl", "active_cl_replay", "active_cl_replay_regularize"
                   ]

    result_txt1 = "method & mse u0 & mse v0 & mse w0 & mse u1 & mse v1 & mse w1\n"
    result_txt2 = "l2 rel u0 & l2 rel v0 & l2 rel w0 & l2 rel u1 & l2 rel v1 & l2 rel w1 \n"
    result_txt3 = "& PDE-Res0 & PDE-Res1 & time \n"


    for method in method_list:
        model_dir = f"./multi_params/{method}/"
        with open(model_dir + "summarize_result.json", "r") as f:
            summarize_result = json.load(f)

        time = "{:.3e}".format(summarize_result["train_time_adam"][0]) + "+" + "{:.3e}".format(
            summarize_result["train_time_lbfgs"][0])
        mse_u0 = "{:.3e}".format(summarize_result["test_error"][0][0]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][0]) + ")"
        mse_v0 = "{:.3e}".format(summarize_result["test_error"][0][1]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][1]) + ")"
        mse_w0 = "{:.3e}".format(summarize_result["test_error"][0][2]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][2]) + ")"
        mse_u1 = "{:.3e}".format(summarize_result["test_error"][0][3]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][3]) + ")"
        mse_v1 = "{:.3e}".format(summarize_result["test_error"][0][3]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][4]) + ")"
        mse_w1 = "{:.3e}".format(summarize_result["test_error"][0][5]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][5]) + ")"
        l2_rel_u0 = "{:.3e}".format(summarize_result["test_error"][0][6]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][6]) + ")"
        l2_rel_v0 = "{:.3e}".format(summarize_result["test_error"][0][7]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][7]) + ")"
        l2_rel_w0 = "{:.3e}".format(summarize_result["test_error"][0][8]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][8]) + ")"
        l2_rel_u1 = "{:.3e}".format(summarize_result["test_error"][0][9]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][9]) + ")"
        l2_rel_v1 = "{:.3e}".format(summarize_result["test_error"][0][10]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][10]) + ")"
        l2_rel_w1 = "{:.3e}".format(summarize_result["test_error"][0][11]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][11]) + ")"
        pde_res0 = "{:.3e}".format(summarize_result["test_error"][0][12]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][12]) + ")"
        pde_res1 = "{:.3e}".format(summarize_result["test_error"][0][13]) + "(std:" + "{:.3e}".format(
            summarize_result["test_error"][1][13]) + ")"
        result_txt1 += f"{method}   &   {mse_u0}   &   {mse_v0}   &   {mse_w0}   &   "
        result_txt1 += f"{mse_u1}   &   {mse_v1}   &   {mse_w1}\n"
        result_txt2 += f"{method}   &   {l2_rel_u0}   &   {l2_rel_v0}   &   {l2_rel_w0}   &   "
        result_txt2 += f"{l2_rel_u1}   &   {l2_rel_v1}   &   {l2_rel_w1}\n"
        result_txt3 += f"{method}   &   {pde_res0}   &   {pde_res1}   &   {time} \n"

    result_txt = result_txt1 + "\n" + result_txt2 + "\n" + result_txt3
    print(result_txt)
    with open("./multi_params/result.txt", "w") as f:
        f.write(result_txt)


def Beltrami_flow_finetune():
    pass

if __name__ == "__main__":

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(device)
    # os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"

    # print(torch.cuda.memory_reserved(device))
    # print(torch.cuda.max_memory_cached(device))
    # torch.cuda.empty_cache()

    # method = "active_greedy"
    # times = 1
    # random_seeds = [0]
    # train = True
    # post_process = True
    # run_Beltrami_flow(method, times, random_seeds, train, post_process)


    for method in [
                    # "uniform",
                   #  "fixed", "fixed_random",
                   #  "active_greedy",
                   #  "active_greedy_replay",
                   # "active_greedy_replay_regularize",
                    "active_cl",
                    # "active_cl_replay",
                   #  "active_cl_replay_regularize"
                    ]:
        times = 3
        train = True
        test = True
        post_process = True
        run_Beltrami_flow(method, times, train, test, post_process)

    result_to_table()

