"""Backend supported: tensorflow.compat.v1, tensorflow, pytorch, paddle

Implementation of Allen-Cahn equation example in paper https://arxiv.org/abs/2111.02801.
"""

# import sys
# sys.pathh.append("../../")

import deepxde as dde
from cl_pinn.training import IterationConfiguredModel
from cl_pinn.paths import case_data_path
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
import sys, os
sys.path.append("../")
# from gen_data import gen_data_param
import torch
import matplotlib
import timeit

# def gen_testdata():
#     data = loadmat("./Allen_Cahn.mat")
#
#     t = data["t"]
#     x = data["x"]
#     u = data["u"]
#
#     xx, tt = np.meshgrid(x, t)
#     # X = np.vstack((np.ravel(xx), np.ravel(tt))).T
#     # y = u.flatten()[:, None]
#     return xx, tt, u

# def gen_data_AllenCahn(nu, rho):
#     param = {"nu": nu, "rho": rho}
#     sol = gen_data_param("AllenCahn", param)
#
#     return sol

def gen_testdata(param):
    nu = param[0]
    rho = param[1]
    file_name = case_data_path(
        "allen_cahn", "AllenCahn_nu_%.2e_rho_%.2e.npy" % (nu, rho)
    )
    u_data = np.load(file_name).astype(np.float32, copy=False)

    return u_data

def pde(x, y, nu=0.001, rho=5.0):
    dy_t = dde.grad.jacobian(y, x, i=0, j=1)
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    return dy_t - nu * dy_xx - rho * (y - y**3)

def get_pde(nu, rho):
    def func(x, y):
        return pde(x, y, nu, rho)
    return func

def visualize_AllenCahn():
    # nu:[0.001,0.1]
    # rho:[1.0, 10.0]
    nu = 0.001
    rho = 5.0
    exact = gen_testdata(np.array([nu, rho]))

    fig, axs = plt.subplots(1, 1, figsize=(8, 4))
    extent = (0.0, 1.0, -1.0, 1.0)
    h = axs.imshow(exact.T, interpolation='nearest', cmap='rainbow', extent=extent,
                     origin='lower', aspect='auto')

    axs.set_xlabel(r'$t$')
    axs.set_ylabel(r'$x$')
    axs.legend(frameon=False, loc='best')
    axs.set_title(r'$u(t,x), \nu=$'+f'{nu:.2e}' + r'$\rho=$' + f'{rho:.2e}', fontsize=10)
    fig.colorbar(h, ax=axs)

    plt.show()

    # xx, tt, exact = gen_testdata()
    # exact2 = gen_data_AllenCahn(nu, rho)
    #
    # fig, axs = plt.subplots(1, 3, figsize=(20, 4))
    # extent = (0.0, 1.0, -1.0, 1.0)
    #
    # h = axs[0].imshow(exact.T, interpolation='nearest', cmap='rainbow', extent=extent,
    #                  origin='lower', aspect='auto')
    # axs[0].set_xlabel(r'$t$')
    # axs[0].set_ylabel(r'$x$')
    # axs[0].legend(frameon=False, loc='best')
    # axs[0].set_title(r'$u(t,x), \nu=$'+f'{nu:.3e}' + r'\rho=' + f'{rho:.3e}', fontsize=10)
    # fig.colorbar(h, ax=axs[0])
    #
    # h = axs[1].imshow(exact2.T, interpolation='nearest', cmap='rainbow', extent=extent,
    #                   origin='lower', aspect='auto')
    # axs[1].set_xlabel(r'$t$')
    # axs[1].set_ylabel(r'$x$')
    # axs[1].legend(frameon=False, loc='best')
    # axs[1].set_title(r'$u(t,x), \nu=$'+f'{nu:.3e}' + r'\rho=' + f'{rho:.3e}', fontsize=10)
    # fig.colorbar(h, ax=axs[1])
    #
    # res = np.abs(exact - exact2)
    # h = axs[2].imshow(res.T, interpolation='nearest', cmap='rainbow', extent=extent,
    #                   origin='lower', aspect='auto')
    # axs[2].set_xlabel(r'$t$')
    # axs[2].set_ylabel(r'$x$')
    # axs[2].legend(frameon=False, loc='best')
    # axs[2].set_title(r'absolute error', fontsize=10)
    # fig.colorbar(h, ax=axs[2])
    #
    # plt.show()

def train_AllenCahn(config):
    nu = config["nu"]
    rho = config["rho"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    num_initial = config["num_initial"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]

    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    pde_func = get_pde(nu, rho)
    data = dde.data.TimePDE(geomtime, pde_func, [], num_domain=num_domain, num_boundary=num_boundary, num_initial=num_initial)
    net = dde.nn.FNN([2] + [net_width] * net_depth + [1], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    model = IterationConfiguredModel(data, net)

    model.compile("adam", lr=0.001)
    losshistory, train_state = model.train(iterations=adam_iterations)
    train_time_adam = model.get_time_cost()
    model.compile("L-BFGS-B")
    losshistory, train_state = model.train(iterations=lbfgs_iterations)
    train_time_lbfgs = model.get_time_cost()

    save_path = "./single_param/" + f"nu_{nu:.4e}_rho_{rho:.4e}_{net_width}_{net_depth}_num_samples_{num_domain}_{num_initial}_{num_boundary}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"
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

def test_AllenCahn(config):
    nu = config["nu"]
    rho = config["rho"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    num_initial = config["num_initial"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]

    model_dir = "./single_param/" + f"nu_{nu:.4e}_rho_{rho:.4e}_{net_width}_{net_depth}_num_samples_{num_domain}_{num_initial}_{num_boundary}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"

    model_file_name = None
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

    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    pde_func = get_pde(nu, rho)
    data = dde.data.TimePDE(geomtime, pde_func, [], num_domain=num_domain, num_boundary=num_boundary,
                            num_initial=num_initial)
    net = dde.nn.FNN([2] + [net_width] * net_depth + [1], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    model = IterationConfiguredModel(data, net)

    model.restore(model_path)

    x = np.linspace(-1, 1, 201)
    t = np.linspace(0, 1, 101)
    xx, tt = np.meshgrid(x, t)
    exact = gen_testdata(np.array([nu, rho]))
    X = np.vstack((np.ravel(xx), np.ravel(tt))).T
    y_true = exact.flatten()[:, None]
    y_pred = model.predict(X)
    f = model.predict(X, operator=pde_func)
    print("Mean residual:", np.mean(np.absolute(f)))
    print("mse:", dde.metrics.mean_squared_error(y_true, y_pred))
    print("L2 relative error:", dde.metrics.l2_relative_error(y_true, y_pred))
    print("max absolute error:", dde.metrics.max_absolute_error(y_true, y_pred))

    y_pred_grid = y_pred.reshape(exact.shape)
    y_true_grid = y_true.reshape(exact.shape)
    y_residue_grid = y_pred_grid - y_true_grid

    fig, axs = plt.subplots(1, 3, figsize=(20, 4))
    extent = (0.0, 1.0, -1.0, 1.0)

    h = axs[0].imshow(y_pred_grid.T, interpolation='nearest', cmap='rainbow', extent=extent,
                     origin='lower', aspect='auto')
    axs[0].set_xlabel(r'$t$')
    axs[0].set_ylabel(r'$x$')
    axs[0].legend(frameon=False, loc='best')
    axs[0].set_title(r'$Predict u(t,x), \nu=$'+f'{nu:.3e},' + r'$\rho=$' + f'{rho:.3e}', fontsize=10)
    fig.colorbar(h, ax=axs[0])

    h = axs[1].imshow(y_true_grid.T, interpolation='nearest', cmap='rainbow', extent=extent,
                      origin='lower', aspect='auto')
    axs[1].set_xlabel(r'$t$')
    axs[1].set_ylabel(r'$x$')
    axs[1].legend(frameon=False, loc='best')
    axs[1].set_title(r'$True u(t,x), \nu=$'+f'{nu:.3e},' + r'$\rho=$' + f'{rho:.3e}', fontsize=10)
    fig.colorbar(h, ax=axs[1])

    h = axs[2].imshow(y_residue_grid.T, interpolation='nearest', cmap='rainbow', extent=extent,
                     origin='lower', aspect='auto',
                     norm=matplotlib.colors.SymLogNorm(linthresh=0.03, vmin=0.0, vmax=1.0))

    axs[2].set_xlabel(r'$t$')
    axs[2].set_ylabel(r'$x$')
    axs[2].legend(frameon=False, loc='best')
    axs[2].set_title(r'absolute error', fontsize=10)
    fig.colorbar(h, ax=axs[2], extend='max')

    plt.show()

    savefig = True
    if savefig:
        fig.savefig(model_dir + f"AllenCahn(nu={nu} rho={rho}).png")

def model_setup():
    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    data = dde.data.TimePDE(geomtime, pde, [], num_domain=8000, num_boundary=400, num_initial=800)
    net = dde.nn.FNN([2] + [20] * 3 + [1], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    model = IterationConfiguredModel(data, net)

    return model

# out = x^2 * cos(pi * x) + t * (1 - x^2) * NN
# bc: x = +-1, out = cos(+-pi) = +-1
# ic: t = 0, out = x^2 * cos(pi * x)
def output_transform(x, y):
    return x[:, 0:1]**2 * torch.cos(np.pi * x[:, 0:1]) + x[:, 1:2] * (1 - x[:, 0:1]**2) * y


if __name__ == "__main__":
    device = torch.device("cuda:1")
    torch.cuda.set_device(device)
    # visualize_AllenCahn()

    config = {"nu": 0.001, "rho":5.0, "net_width": 30, "net_depth": 4, "num_domain": 10000, "num_boundary": 400,
              "num_initial": 800, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000}

    # train_AllenCahn(config)
    test_AllenCahn(config)

    #
    #
    #
    # config = {"nu": 0.01, "rho": 5.0, "net_width": 20, "net_depth": 3, "num_domain": 10000, "num_boundary": 400,
    #           "num_initial": 800, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000}
    #
    # train_AllenCahn(config)
    # test_AllenCahn(config)



    # config = {"nu": 0.1, "rho": 5.0, "net_width": 20, "net_depth": 3, "num_domain": 10000, "num_boundary": 400,
    #           "num_initial": 800, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 5000}
    #
    # # train_AllenCahn(config)
    # test_AllenCahn(config)



    # config = {"nu": 0.001, "rho": 3.0, "net_width": 20, "net_depth": 3, "num_domain": 10000, "num_boundary": 400,
    #           "num_initial": 800, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000}
    #
    # # train_AllenCahn(config)
    # test_AllenCahn(config)

    #
    # config = {"nu": 0.01, "rho": 3.0, "net_width": 20, "net_depth": 3, "num_domain": 10000, "num_boundary": 400,
    #           "num_initial": 800, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000}
    #
    # train_AllenCahn(config)
    # test_AllenCahn(config)



    # config = {"nu": 0.1, "rho": 3.0, "net_width": 20, "net_depth": 3, "num_domain": 10000, "num_boundary": 400,
    #           "num_initial": 800, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 2000}
    #
    # # train_AllenCahn(config)
    # test_AllenCahn(config)

