import deepxde as dde
from cl_pinn.training import IterationConfiguredModel
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
torch.cuda.device('cuda:1')

def pde(x, u, Re=20):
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

def get_pde(Re):
    def func(x, y):
        return pde(x, y, Re)
    return func

def u_func(x, l):
    return 1 - np.exp(l * x[:, 0:1]) * np.cos(2 * np.pi * x[:, 1:2])


def v_func(x, l):
    return l / (2 * np.pi) * np.exp(l * x[:, 0:1]) * np.sin(2 * np.pi * x[:, 1:2])


def p_func(x, l):
    return 1 / 2 * (1 - np.exp(2 * l * x[:, 0:1]))

def get_u_func(l):
    def func(x):
        return u_func(x, l)
    return func

def get_v_func(l):
    def func(x):
        return v_func(x, l)
    return func

def get_p_func(l):
    def func(x):
        return p_func(x, l)
    return func

def boundary_outflow(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], 1)

def visualize_Kovasznay():
    Re = 50
    nu = 1 / Re
    l = 1 / (2 * nu) - np.sqrt(1 / (4 * nu ** 2) + 4 * np.pi ** 2)

    x = np.linspace(-0.5, 1.0, 100)
    y = np.linspace(-0.5, 1.5, 100)
    X, Y = np.meshgrid(x, y)
    X_star = np.hstack((X.flatten()[:, None], Y.flatten()[:, None]))

    U = u_func(X_star, l)
    V = v_func(X_star, l)
    P = p_func(X_star, l)

    U_grid = U.reshape(X.shape)
    V_grid = V.reshape(X.shape)
    P_grid = P.reshape(X.shape)

    fig, axs = plt.subplots(1, 4, figsize=(20, 6))
    extent = (-0.5, 1.0, -0.5, 1.5)
    plt.subplots_adjust(wspace=0.4)

    h = axs[0].imshow(U_grid, interpolation='nearest', cmap='rainbow', extent=extent,
                   origin='lower', aspect='auto')
    axs[0].set_xlabel(r'$x$')
    axs[0].set_ylabel(r'$y$')
    axs[0].legend(frameon=False, loc='best')
    axs[0].set_title(r'$u(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[0])

    h = axs[1].imshow(V_grid, interpolation='nearest', cmap='rainbow', extent=extent,
                   origin='lower', aspect='auto')
    axs[1].set_xlabel(r'$x$')
    axs[1].set_ylabel(r'$y$')
    axs[1].legend(frameon=False, loc='best')
    axs[1].set_title(r'$v(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[1])

    h = axs[2].imshow(P_grid, interpolation='nearest', cmap='rainbow', extent=extent,
                     origin='lower', aspect='auto')
    axs[2].set_xlabel(r'$x$')
    axs[2].set_ylabel(r'$y$')
    axs[2].legend(frameon=False, loc='best')
    axs[2].set_title(r'$p(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[2])

    strm = axs[3].streamplot(X, Y, U_grid, V_grid, color='k' ,linewidth=1, density=3)
    axs[3].set_xlabel(r'$x$')
    axs[3].set_ylabel(r'$y$')
    axs[3].set_title('Velocity field', fontsize=10)


    fig.suptitle(r'Kovasznay flow, $Re = $' + f'{Re}', fontsize=16)

    plt.show()

def train_Kovasznay(config):
    Re = config["Re"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]

    nu = 1 / Re
    l = 1 / (2 * nu) - np.sqrt(1 / (4 * nu ** 2) + 4 * np.pi ** 2)

    u_sol = get_u_func(l)
    v_sol = get_v_func(l)
    p_sol = get_p_func(l)
    pde_func = get_pde(Re)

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

    data = dde.data.PDE(
        spatial_domain,
        pde_func,
        [boundary_condition_u, boundary_condition_v, boundary_condition_right_p],
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_test=10000,
        train_distribution=train_distribution,
    )

    net = dde.nn.FNN([2] + net_depth * [net_width] + [3], "tanh", "Glorot normal")

    model = IterationConfiguredModel(data, net)

    model.compile("adam", lr=0.001)
    losshistory, train_state = model.train(iterations=adam_iterations)
    train_time_adam = model.get_time_cost()
    model.compile("L-BFGS-B")
    losshistory, train_state = model.train(iterations=lbfgs_iterations)
    train_time_lbfgs = model.get_time_cost()

    save_path = "./single_param/" + f"Re_{Re:.3e}_{net_width}_{net_depth}_num_samples_{num_domain}_{num_boundary}_distribution_{train_distribution}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"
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

def test_Kovasznay(config):

    Re = config["Re"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]

    nu = 1 / Re
    l = 1 / (2 * nu) - np.sqrt(1 / (4 * nu ** 2) + 4 * np.pi ** 2)

    u_sol = get_u_func(l)
    v_sol = get_v_func(l)
    p_sol = get_p_func(l)
    pde_func = get_pde(Re)

    model_dir = "./single_param/" + f"Re_{Re:.3e}_{net_width}_{net_depth}_num_samples_{num_domain}_{num_boundary}_distribution_{train_distribution}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"

    model_file_name = None
    if model_file_name:
        model_path = model_dir + model_file_name
    else:
        files = os.listdir(model_dir)
        model_file_names = [item for item in files if item.startswith("model")]
        model_file_names.sort(reverse=True)
        if len(model_file_names) > 0:
            model_file_name = model_file_names[0]
            model_path = model_dir + model_file_name
        else:
            raise Exception("No model file found!")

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

    data = dde.data.PDE(
        spatial_domain,
        pde_func,
        [boundary_condition_u, boundary_condition_v, boundary_condition_right_p],
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_test=10000,
        train_distribution=train_distribution,
    )

    net = dde.nn.FNN([2] + net_depth * [net_width] + [3], "tanh", "Glorot normal")

    model = IterationConfiguredModel(data, net)

    model.restore(model_path)

    X = spatial_domain.random_points(100000)
    output = model.predict(X)
    u_pred = output[:, 0]
    v_pred = output[:, 1]
    p_pred = output[:, 2]

    u_exact = u_sol(X).reshape(-1)
    v_exact = v_sol(X).reshape(-1)
    p_exact = p_sol(X).reshape(-1)

    f = model.predict(X, operator=pde_func)

    l2_difference_u = dde.metrics.l2_relative_error(u_exact, u_pred)
    l2_difference_v = dde.metrics.l2_relative_error(v_exact, v_pred)
    l2_difference_p = dde.metrics.l2_relative_error(p_exact, p_pred)
    residual = np.mean(np.absolute(f))

    print("Mean residual:", residual)
    print("L2 relative error in u:", l2_difference_u)
    print("L2 relative error in v:", l2_difference_v)
    print("L2 relative error in p:", l2_difference_p)

    x = np.linspace(-0.5, 1.0, 100)
    y = np.linspace(-0.5, 1.5, 100)
    X, Y = np.meshgrid(x, y)
    X_star = np.hstack((X.flatten()[:, None], Y.flatten()[:, None]))

    U = u_sol(X_star)
    V = v_sol(X_star)
    P = p_sol(X_star)

    U_grid = U.reshape(X.shape)
    V_grid = V.reshape(X.shape)
    P_grid = P.reshape(X.shape)

    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    extent = (-0.5, 1.0, -0.5, 1.5)
    plt.subplots_adjust(wspace=0.4)

    h = axs[0].imshow(U_grid, interpolation='nearest', cmap='rainbow', extent=extent,
                      origin='lower', aspect='auto')
    axs[0].set_xlabel(r'$x$')
    axs[0].set_ylabel(r'$y$')
    axs[0].set_title(r'$u(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[0])

    h = axs[1].imshow(V_grid, interpolation='nearest', cmap='rainbow', extent=extent,
                      origin='lower', aspect='auto')
    axs[1].set_xlabel(r'$x$')
    axs[1].set_ylabel(r'$y$')
    axs[1].set_title(r'$v(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[1])

    h = axs[2].imshow(P_grid, interpolation='nearest', cmap='rainbow', extent=extent,
                      origin='lower', aspect='auto')
    axs[2].set_xlabel(r'$x$')
    axs[2].set_ylabel(r'$y$')
    axs[2].set_title(r'$p(x,y)$', fontsize=10)
    fig.colorbar(h, ax=axs[2])

    strm = axs[3].streamplot(X, Y, U_grid, V_grid, color='k', linewidth=1, density=3)
    axs[3].set_xlabel(r'$x$')
    axs[3].set_ylabel(r'$y$')
    axs[3].set_title('Velocity field', fontsize=10)

    fig.suptitle(r'Kovasznay flow, $Re = $' + f'{Re}', fontsize=16)

    plt.show()

    savefig = True
    if savefig:
        fig.savefig(model_dir + f"Kovaszney(Re={Re}).png")


if __name__ == "__main__":


    visualize_Kovasznay()

    # config = {"Re": 20.0, "net_width": 50, "net_depth": 4, "num_domain": 2601, "num_boundary": 400,
    #           "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000}

    # train_Kovasznay(config)

    # test_Kovasznay(config)
