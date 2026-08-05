"""Backend supported: tensorflow.compat.v1, tensorflow, pytorch, paddle"""
import deepxde as dde
from cl_pinn.training import IterationConfiguredModel
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
# device = torch.device("cuda:0,1")
# torch.cuda.set_device(device)
# device = torch.cuda.device('cuda:1')
# torch.cuda.set_device(device)

# a = 1
# d = 1
# Re = 1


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


def u_func(x, a=1, d=1):
    return (
        -a
        * (
            np.exp(a * x[:, 0:1]) * np.sin(a * x[:, 1:2] + d * x[:, 2:3])
            + np.exp(a * x[:, 2:3]) * np.cos(a * x[:, 0:1] + d * x[:, 1:2])
        )
        * np.exp(-(d ** 2) * x[:, 3:4])
    )


def v_func(x, a=1, d=1):
    return (
        -a
        * (
            np.exp(a * x[:, 1:2]) * np.sin(a * x[:, 2:3] + d * x[:, 0:1])
            + np.exp(a * x[:, 0:1]) * np.cos(a * x[:, 1:2] + d * x[:, 2:3])
        )
        * np.exp(-(d ** 2) * x[:, 3:4])
    )


def w_func(x, a=1, d=1):
    return (
        -a
        * (
            np.exp(a * x[:, 2:3]) * np.sin(a * x[:, 0:1] + d * x[:, 1:2])
            + np.exp(a * x[:, 1:2]) * np.cos(a * x[:, 2:3] + d * x[:, 0:1])
        )
        * np.exp(-(d ** 2) * x[:, 3:4])
    )


def p_func(x, a=1, d=1):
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

def get_u_func(a, d):
    def func(x):
        return u_func(x, a, d)
    return func

def get_v_func(a, d):
    def func(x):
        return v_func(x, a, d)
    return func

def get_w_func(a, d):
    def func(x):
        return w_func(x, a, d)
    return func

def get_p_func(a, d):
    def func(x):
        return p_func(x, a, d)
    return func

def visualize_Beltrami():
    a = 1
    d = 1 # [-2,2]
    u_func = get_u_func(a, d)
    v_func = get_v_func(a, d)
    w_func = get_w_func(a, d)
    p_func = get_p_func(a, d)

    x = np.linspace(-1.0, 1.0, 100)
    y = np.linspace(-1.0, 1.0, 100)

    X, Y = np.meshgrid(x, y)
    Z = np.ones_like(X) * 0.0
    T = np.ones_like(X) * 1.0
    X_star = np.hstack((X.flatten()[:, None], Y.flatten()[:, None], Z.flatten()[:, None], T.flatten()[:, None]))

    U_star = u_func(X_star)
    V_star = v_func(X_star)
    W_star = w_func(X_star)
    P_star = p_func(X_star)

    U_grid = U_star.reshape(X.shape)
    V_grid = V_star.reshape(X.shape)
    W_grid = W_star.reshape(X.shape)
    P_grid = P_star.reshape(X.shape)

    fig, axs = plt.subplots(1, 4, figsize=(20, 4))
    extent = (-1.0, 1.0, -1.0, 1.0)

    h = axs[0].contourf(X, Y, U_grid, cmap='rainbow', levels=20, extent=extent)
    axs[0].set_xlabel(r'$x$')
    axs[0].set_ylabel(r'$y$')
    axs[0].legend(frameon=False, loc='best')
    axs[0].set_title(r'$u(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[0])

    h = axs[1].contourf(X, Y, V_grid, cmap='rainbow', levels=20, extent=extent)
    axs[1].set_xlabel(r'$x$')
    axs[1].set_ylabel(r'$y$')
    axs[1].legend(frameon=False, loc='best')
    axs[1].set_title(r'$v(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[1])

    h = axs[2].contourf(X, Y, W_grid, cmap='rainbow', levels=20, extent=extent)
    axs[2].set_xlabel(r'$x$')
    axs[2].set_ylabel(r'$y$')
    axs[2].legend(frameon=False, loc='best')
    axs[2].set_title(r'$w(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[2])

    h = axs[3].contourf(X, Y, P_grid, cmap='rainbow', levels=20, extent=extent)
    axs[3].set_xlabel(r'$x$')
    axs[3].set_ylabel(r'$y$')
    axs[3].legend(frameon=False, loc='best')
    axs[3].set_title(r'$p(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[3])

    fig.suptitle(r'Beltrami flow', fontsize=16)

    plt.show()

    pass

def train_Beltrami(config):
    a = config["a"]  # [0,1]
    d = config["d"]  # [-2,2]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    num_initial = config["num_initial"]
    num_boundary = config["num_boundary"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]


    u_func = get_u_func(a, d)
    v_func = get_v_func(a, d)
    w_func = get_w_func(a, d)
    p_func = get_p_func(a, d)

    spatial_domain = dde.geometry.Cuboid(xmin=[-1, -1, -1], xmax=[1, 1, 1])
    temporal_domain = dde.geometry.TimeDomain(0, 1)
    spatio_temporal_domain = dde.geometry.GeometryXTime(spatial_domain, temporal_domain)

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

    data = dde.data.TimePDE(
        spatio_temporal_domain,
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
        num_test=10000,
        train_distribution=train_distribution,
    )

    net = dde.nn.FNN([4] + net_depth * [net_width] + [4], "tanh", "Glorot normal")

    model = IterationConfiguredModel(data, net)

    model.compile("adam", lr=1e-3, loss_weights=[1, 1, 1, 1, 100, 100, 100, 100, 100, 100])
    losshistory, train_state = model.train(iterations=adam_iterations)
    train_time_adam = model.get_time_cost()

    if lbfgs_iterations > 0:
        model.compile("L-BFGS", loss_weights=[1, 1, 1, 1, 100, 100, 100, 100, 100, 100])
        losshistory, train_state = model.train(iterations=lbfgs_iterations)
        train_time_lbfgs = model.get_time_cost()
    else:
        train_time_lbfgs = 0

    save_path = "./single_param/" + f"a_{a:.2e}_d_{d:.2e}_{net_width}_{net_depth}_num_samples_{num_domain}_{num_boundary}_{num_initial}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"
    if not os.path.exists(save_path):
        os.mkdir(save_path)
    model.save(save_path)

    config["train_time_adam"] = train_time_adam
    config["train_time_lbfgs"] = train_time_lbfgs

    device_properties = torch.cuda.get_device_properties(0)
    config["cuda_available"] = torch.cuda.is_available()
    config["cuda_device_name"] = device_properties.name
    config["cuda_device_memory"] = device_properties.total_memory

    dde.utils.saveplot(losshistory, train_state, issave=True, isplot=False, output_dir=save_path)
    dde.utils.saveconfig(config, save_path)


def test_Beltrami(config, plot=True):
    a = config["a"]  # [0,1]
    d = config["d"]  # [-2,2]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    num_initial = config["num_initial"]
    num_boundary = config["num_boundary"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]

    u_func = get_u_func(a, d)
    v_func = get_v_func(a, d)
    w_func = get_w_func(a, d)
    p_func = get_p_func(a, d)

    model_dir = "./single_param/" + f"a_{a:.2e}_d_{d:.2e}_{net_width}_{net_depth}_num_samples_{num_domain}_{num_boundary}_{num_initial}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"

    model_file_name = None
    if model_file_name:
        model_path = model_dir + model_file_name
    else:
        files = os.listdir(model_dir)
        model_file_names = [item for item in files if item.startswith("model")]
        if len(model_file_names) > 0:
            model_file_name = model_file_names[0]
            model_path = model_dir + model_file_name
        else:
            raise Exception("No model file found!")

    spatial_domain = dde.geometry.Cuboid(xmin=[-1, -1, -1], xmax=[1, 1, 1])
    temporal_domain = dde.geometry.TimeDomain(0, 1)
    spatio_temporal_domain = dde.geometry.GeometryXTime(spatial_domain, temporal_domain)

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

    data = dde.data.TimePDE(
        spatio_temporal_domain,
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
        num_test=10000,
        train_distribution=train_distribution,
    )

    net = dde.nn.FNN([4] + net_depth * [net_width] + [4], "tanh", "Glorot normal")

    model = IterationConfiguredModel(data, net)

    model.restore(model_path)

    x, y, z = np.meshgrid(
        np.linspace(-1, 1, 10), np.linspace(-1, 1, 10), np.linspace(-1, 1, 10)
    )

    X = np.vstack((np.ravel(x), np.ravel(y), np.ravel(z))).T

    t_0 = np.zeros(1000).reshape(1000, 1)
    t_1 = np.ones(1000).reshape(1000, 1)

    X_0 = np.hstack((X, t_0))
    X_1 = np.hstack((X, t_1))

    output_0 = model.predict(X_0)
    output_1 = model.predict(X_1)

    u_pred_0 = output_0[:, 0].reshape(-1)
    v_pred_0 = output_0[:, 1].reshape(-1)
    w_pred_0 = output_0[:, 2].reshape(-1)
    p_pred_0 = output_0[:, 3].reshape(-1)

    u_exact_0 = u_func(X_0).reshape(-1)
    v_exact_0 = v_func(X_0).reshape(-1)
    w_exact_0 = w_func(X_0).reshape(-1)
    p_exact_0 = p_func(X_0).reshape(-1)

    u_pred_1 = output_1[:, 0].reshape(-1)
    v_pred_1 = output_1[:, 1].reshape(-1)
    w_pred_1 = output_1[:, 2].reshape(-1)
    p_pred_1 = output_1[:, 3].reshape(-1)

    u_exact_1 = u_func(X_1).reshape(-1)
    v_exact_1 = v_func(X_1).reshape(-1)
    w_exact_1 = w_func(X_1).reshape(-1)
    p_exact_1 = p_func(X_1).reshape(-1)

    f_0 = model.predict(X_0, operator=pde)
    f_1 = model.predict(X_1, operator=pde)

    l2_difference_u_0 = dde.metrics.l2_relative_error(u_exact_0, u_pred_0)
    l2_difference_v_0 = dde.metrics.l2_relative_error(v_exact_0, v_pred_0)
    l2_difference_w_0 = dde.metrics.l2_relative_error(w_exact_0, w_pred_0)
    l2_difference_p_0 = dde.metrics.l2_relative_error(p_exact_0, p_pred_0)
    residual_0 = np.mean(np.absolute(f_0))

    l2_difference_u_1 = dde.metrics.l2_relative_error(u_exact_1, u_pred_1)
    l2_difference_v_1 = dde.metrics.l2_relative_error(v_exact_1, v_pred_1)
    l2_difference_w_1 = dde.metrics.l2_relative_error(w_exact_1, w_pred_1)
    l2_difference_p_1 = dde.metrics.l2_relative_error(p_exact_1, p_pred_1)
    residual_1 = np.mean(np.absolute(f_1))

    print("Accuracy at t = 0:")
    print("Mean residual:", residual_0)
    print("L2 relative error in u:", l2_difference_u_0)
    print("L2 relative error in v:", l2_difference_v_0)
    print("L2 relative error in w:", l2_difference_w_0)
    print("\n")
    print("Accuracy at t = 1:")
    print("Mean residual:", residual_1)
    print("L2 relative error in u:", l2_difference_u_1)
    print("L2 relative error in v:", l2_difference_v_1)
    print("L2 relative error in w:", l2_difference_w_1)

    if plot:
        x = np.linspace(-1.0, 1.0, 100)
        y = np.linspace(-1.0, 1.0, 100)

        t_slice = 1.0
        z_slice = 1.0

        X, Y = np.meshgrid(x, y)
        Z = np.ones_like(X) * z_slice
        T = np.ones_like(X) * t_slice
        X_star = np.hstack((X.flatten()[:, None], Y.flatten()[:, None], Z.flatten()[:, None], T.flatten()[:, None]))

        U_star = u_func(X_star)
        V_star = v_func(X_star)
        W_star = w_func(X_star)
        # P_star = p_func(X_star)

        U_grid = U_star.reshape(X.shape)
        V_grid = V_star.reshape(X.shape)
        W_grid = W_star.reshape(X.shape)
        # P_grid = P_star.reshape(X.shape)

        predict = model.predict(X_star)

        U_grid_predict = predict[:, 0].reshape(X.shape)
        V_grid_predict = predict[:, 1].reshape(X.shape)
        W_grid_predict = predict[:, 2].reshape(X.shape)
        # P_grid_predict = predict[:, 3].reshape(X.shape)

        U_grid_error  = np.abs(U_grid - U_grid_predict)
        V_grid_error  = np.abs(V_grid - V_grid_predict)
        W_grid_error  = np.abs(W_grid - W_grid_predict)
        # P_grid_error  = np.abs(P_grid - P_grid_predict)

        fig, axs = plt.subplots(3, 3, figsize=(20, 12))
        extent = (-1.0, 1.0, -1.0, 1.0)
        plt.subplots_adjust(wspace=0.4, hspace=0.4)

        h = axs[0,0].contourf(X, Y, U_grid, cmap='rainbow', levels=20, extent=extent)
        axs[0,0].set_xlabel(r'$x$')
        axs[0,0].set_ylabel(r'$y$')
        axs[0,0].legend(frameon=False, loc='best')
        axs[0,0].set_title(r'$u(x,y)$ true', fontsize=10)
        fig.colorbar(h, ax=axs[0,0])

        h = axs[0,1].contourf(X, Y, V_grid, cmap='rainbow', levels=20, extent=extent)
        axs[0,1].set_xlabel(r'$x$')
        axs[0,1].set_ylabel(r'$y$')
        axs[0,1].legend(frameon=False, loc='best')
        axs[0,1].set_title(r'$v(x,y)$ true', fontsize=10)
        fig.colorbar(h, ax=axs[0,1])

        h = axs[0,2].contourf(X, Y, W_grid, cmap='rainbow', levels=20, extent=extent)
        axs[0,2].set_xlabel(r'$x$')
        axs[0,2].set_ylabel(r'$y$')
        axs[0,2].legend(frameon=False, loc='best')
        axs[0,2].set_title(r'$w(x,y)$ true', fontsize=10)
        fig.colorbar(h, ax=axs[0,2])

        # h = axs[0,3].contourf(X, Y, P_grid, cmap='rainbow', levels=20, extent=extent)
        # axs[0,3].set_xlabel(r'$x$')
        # axs[0,3].set_ylabel(r'$y$')
        # axs[0,3].legend(frameon=False, loc='best')
        # axs[0,3].set_title(r'$p(x,y)$ true', fontsize=10)
        # fig.colorbar(h, ax=axs[0,3])

        h = axs[1,0].contourf(X, Y, U_grid_predict, cmap='rainbow', levels=20, extent=extent)
        axs[1,0].set_xlabel(r'$x$')
        axs[1,0].set_ylabel(r'$y$')
        axs[1,0].legend(frameon=False, loc='best')
        axs[1,0].set_title(r'$u(x,y)$ predict', fontsize=10)
        fig.colorbar(h, ax=axs[1,0])

        h = axs[1,1].contourf(X, Y, V_grid_predict, cmap='rainbow', levels=20, extent=extent)
        axs[1,1].set_xlabel(r'$x$')
        axs[1,1].set_ylabel(r'$y$')
        axs[1,1].legend(frameon=False, loc='best')
        axs[1,1].set_title(r'$v(x,y)$ predict', fontsize=10)
        fig.colorbar(h, ax=axs[1,1])

        h = axs[1,2].contourf(X, Y, W_grid_predict, cmap='rainbow', levels=20, extent=extent)
        axs[1,2].set_xlabel(r'$x$')
        axs[1,2].set_ylabel(r'$y$')
        axs[1,2].legend(frameon=False, loc='best')
        axs[1,2].set_title(r'$w(x,y)$ predict', fontsize=10)
        fig.colorbar(h, ax=axs[1,2])

        # h = axs[1,3].contourf(X, Y, P_grid_predict, cmap='rainbow', levels=20, extent=extent)
        # axs[1,3].set_xlabel(r'$x$')
        # axs[1,3].set_ylabel(r'$y$')
        # axs[1,3].legend(frameon=False, loc='best')
        # axs[1,3].set_title(r'$p(x,y)$ predict', fontsize=10)
        # fig.colorbar(h, ax=axs[1,3])

        h = axs[2, 0].contourf(X, Y, U_grid_error, cmap='rainbow', levels=20, extent=extent)
        axs[2, 0].set_xlabel(r'$x$')
        axs[2, 0].set_ylabel(r'$y$')
        axs[2, 0].legend(frameon=False, loc='best')
        axs[2, 0].set_title(r'$u(x,y)$ error', fontsize=10)
        fig.colorbar(h, ax=axs[2, 0])

        h = axs[2, 1].contourf(X, Y, V_grid_error, cmap='rainbow', levels=20, extent=extent)
        axs[2, 1].set_xlabel(r'$x$')
        axs[2, 1].set_ylabel(r'$y$')
        axs[2, 1].legend(frameon=False, loc='best')
        axs[2, 1].set_title(r'$v(x,y)$ error', fontsize=10)
        fig.colorbar(h, ax=axs[2, 1])

        h = axs[2, 2].contourf(X, Y, W_grid_error, cmap='rainbow', levels=20, extent=extent)
        axs[2, 2].set_xlabel(r'$x$')
        axs[2, 2].set_ylabel(r'$y$')
        axs[2, 2].legend(frameon=False, loc='best')
        axs[2, 2].set_title(r'$w(x,y)$ error', fontsize=10)
        fig.colorbar(h, ax=axs[2, 2])

        # h = axs[2, 3].contourf(X, Y, P_grid_error, cmap='rainbow', levels=20, extent=extent)
        # axs[2, 3].set_xlabel(r'$x$')
        # axs[2, 3].set_ylabel(r'$y$')
        # axs[2, 3].legend(frameon=False, loc='best')
        # axs[2, 3].set_title(r'$p(x,y)$ error', fontsize=10)
        # fig.colorbar(h, ax=axs[2, 3])

        fig.suptitle(f'Beltrami flow with a = {a}, d = {d}, t = {t_slice}, z = {z_slice}', fontsize=16)

        plt.show()

if __name__ == "__main__":
    # visualize_Beltrami()

    # config = {"a": 2.0, "d": 2.0, "net_width": 50, "net_depth": 6, "num_domain": 20000, "num_boundary": 1000,
    #           "num_initial": 1000, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000}

    # config = {"a": 1.0, "d": 1.0, "net_width": 50, "net_depth": 6, "num_domain": 8000, "num_boundary": 1000,
    #           "num_initial": 1000, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000} # l2 relative error: 6e-4, 8e-4, 6e-4

    config = {"a": 1.0, "d": 1.0, "net_width": 50, "net_depth": 6, "num_domain": 20000, "num_boundary": 1000,
              "num_initial": 1000, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000} # l2 relative error: 4e-4, 4e-4, 4e-4

    # train_Beltrami(config)

    test_Beltrami(config, plot=True)