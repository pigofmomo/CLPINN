import deepxde as dde
from cl_pinn.training import IterationConfiguredModel
from cl_pinn.paths import case_data_path
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.append("../")
# from gen_data import gen_data_param
import torch
import matplotlib
from mpl_toolkits.axes_grid1 import make_axes_locatable
import timeit
sys.path.append("../deepxde")
import deepxde.config as cfg

# def gen_testdata():
#     data = np.load("./Burgers.npz")
#     t, x, exact = data["t"], data["x"], data["usol"].T
#     xx, tt = np.meshgrid(x, t)
#     # X = np.vstack((np.ravel(xx), np.ravel(tt))).T
#     # y = exact.flatten()[:, None]
#     return xx, tt, exact

# def gen_data_Burgers(nu):
#     param = {"nu": nu}
#     sol = gen_data_param("Burgers", param)
#
#     return sol

def gen_testdata(nu):
    # nu = nu[0]
    file_name = case_data_path("burgers", "Burgers_nu_%.2e.npy" % nu)
    u_data = np.load(file_name).astype(cfg.real(np), copy=False)

    return u_data

def pde(x, y, nu=0.01):
    coeff = nu / np.pi
    dy_x = dde.grad.jacobian(y, x, i=0, j=0)
    dy_t = dde.grad.jacobian(y, x, i=0, j=1)
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    residue = dy_t + y * dy_x - coeff * dy_xx
    return residue

def bc_fun(x):
    return 0

def ic_fun(x):
    return -np.sin(np.pi * x[:, 0:1])

def on_boundary_func(_, on_boundary):
    return on_boundary

def on_initial_func(_, on_initial):
    return on_initial

def visualize_Burgers():
    # nu = 0.01 / np.pi
    # nu = 0.001
    # exact = gen_data_Burgers(nu)
    # fig, axs = plt.subplots(1, 1, figsize=(8, 4))
    # extent = (0.0, 1.0, -1.0, 1.0)
    # h = axs.imshow(exact.T, interpolation='nearest', cmap='rainbow', extent=extent,
    #                  origin='lower', aspect='auto')
    #
    # axs.set_xlabel(r'$t$')
    # axs.set_ylabel(r'$x$')
    # axs.legend(frameon=False, loc='best')
    # axs.set_title(r'$u(t,x), \nu=$'+f'{nu:.3e}', fontsize=10)
    # fig.colorbar(h, ax=axs)
    #
    # plt.show()

    # xx, tt, exact = gen_testdata()
    # nu = 0.01
    # exact2 = gen_data_Burgers(nu)
    #
    # fig, axs = plt.subplots(1, 3, figsize=(20, 4))
    # extent = (0.0, 1.0, -1.0, 1.0)
    #
    #
    # h = axs[0].imshow(exact.T, interpolation='nearest', cmap='rainbow', extent=extent,
    #                  origin='lower', aspect='auto')
    # axs[0].set_xlabel(r'$t$')
    # axs[0].set_ylabel(r'$x$')
    # axs[0].legend(frameon=False, loc='best')
    # axs[0].set_title(r'$u(t,x), \nu=0.01/\pi$', fontsize=10)
    # fig.colorbar(h, ax=axs[0])
    #
    # h = axs[1].imshow(exact2.T, interpolation='nearest', cmap='rainbow', extent=extent,
    #                   origin='lower', aspect='auto')
    # axs[1].set_xlabel(r'$t$')
    # axs[1].set_ylabel(r'$x$')
    # axs[1].legend(frameon=False, loc='best')
    # axs[1].set_title(r'$u(t,x), \nu=0.01/\pi$', fontsize=10)
    # fig.colorbar(h, ax=axs[1])

    # res = np.abs(exact - exact2)
    # h = axs[2].imshow(res.T, interpolation='nearest', cmap='rainbow', extent=extent,
    #                   origin='lower', aspect='auto')
    # axs[2].set_xlabel(r'$t$')
    # axs[2].set_ylabel(r'$x$')
    # axs[2].legend(frameon=False, loc='best')
    # axs[2].set_title(r'residue', fontsize=10)
    # fig.colorbar(h, ax=axs[2])

    plt.show()

def get_pde(nu):
    def func(x, y):
        return pde(x, y, nu)
    return func

def gen_anchors():
    anchors = np.empty((0, 2))
    x = np.array([[-0.01], [0.00], [0.01]])
    t = np.linspace(0, 1, 100)[None, :].T
    for i in range(x.shape[0]):
        x_tile = np.tile(x[i], (t.shape[0], 1))
        anchors = np.vstack((anchors, np.hstack((x_tile, t))))

    return anchors

def train_Burgers(config):
    nu = config["nu"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    num_initial = config["num_initial"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]
    if_anchor = config["anchors"]

    loss_weight = config["loss_weight"]
    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    bc = dde.icbc.DirichletBC(geomtime, bc_fun, on_boundary_func)
    ic = dde.icbc.IC(geomtime, ic_fun, on_initial_func)

    pde_func = get_pde(nu)

    if if_anchor:
        anchors = gen_anchors()
    else:
        anchors = None
    data = dde.data.TimePDE(
        geomtime, pde_func, [bc, ic], num_domain=num_domain, num_boundary=num_boundary, num_initial=num_initial,
        train_distribution=train_distribution, anchors=anchors)

    net = dde.nn.FNN([2] + [net_width] * net_depth + [1], "tanh", "Glorot normal")
    model = IterationConfiguredModel(data, net)

    model.compile("adam", lr=0.001, loss_weights=loss_weight)
    losshistory, train_state = model.train(iterations=adam_iterations)
    train_time_adam = model.get_time_cost()
    model.compile("L-BFGS-B", loss_weights=loss_weight)
    losshistory, train_state = model.train(iterations=lbfgs_iterations)
    train_time_lbfgs = model.get_time_cost()

    save_path = "./single_param/" + f"nu_{nu:.4e}_lossweight_{str(loss_weight)}_anchors_{str(if_anchor)}_{train_distribution}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    model.save(save_path)

    config["train_time_adam"] = train_time_adam
    config["train_time_lbfgs"] = train_time_lbfgs

    device_properties = torch.cuda.get_device_properties(0)
    config["cuda_available"] = torch.cuda.is_available()
    config["cuda_device_name"] = device_properties.name
    config["cuda_device_memory"] = device_properties.total_memory

    dde.utils.saveplot(losshistory, train_state, issave=True, isplot=False, output_dir=save_path)
    dde.utils.saveconfig(config, save_path)

    pass

def test_Burgers(config):

    nu = config["nu"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    num_boundary = config["num_boundary"]
    num_initial = config["num_initial"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]
    loss_weight = config["loss_weight"]
    if_anchor = config["anchors"]

    model_dir = "./single_param/" + f"nu_{nu:.4e}_lossweight_{str(loss_weight)}_anchors_{str(if_anchor)}_{train_distribution}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"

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

    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    bc = dde.icbc.DirichletBC(geomtime, bc_fun, on_boundary_func)
    ic = dde.icbc.IC(geomtime, ic_fun, on_initial_func)

    pde_func = get_pde(nu)
    if if_anchor:
        anchors = gen_anchors()
    else:
        anchors = None
    data = dde.data.TimePDE(
        geomtime, pde_func, [bc, ic], num_domain=num_domain, num_boundary=num_boundary, num_initial=num_initial,
        train_distribution=train_distribution, anchors=anchors)

    net = dde.nn.FNN([2] + [net_width] * net_depth + [1], "tanh", "Glorot normal")
    model = IterationConfiguredModel(data, net)

    model.restore(model_path)

    x = np.linspace(-1, 1, 200)
    t = np.linspace(0, 1, 100)
    xx, tt = np.meshgrid(x, t)
    exact = gen_testdata(nu)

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

    extent = (0.0, 1.0, -1.0, 1.0)
    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    h = ax[0].imshow(y_pred_grid.T, interpolation='nearest', cmap='rainbow', extent=extent,
                  origin='lower', aspect='auto')

    ax[0].set_xlabel('$t$')
    ax[0].set_ylabel('$x$')
    ax[0].legend(frameon=False, loc='best')
    ax[0].set_title("Predict " + r'$u(t,x)$', fontsize=10)
    fig.colorbar(h, ax=ax[0])

    h = ax[1].imshow(y_true_grid.T, interpolation='nearest', cmap='rainbow', extent=extent,
                 origin='lower', aspect='auto')

    ax[1].set_xlabel('$t$')
    ax[1].set_ylabel('$x$')
    ax[1].legend(frameon=False, loc='best')
    ax[1].set_title("True " + r'$u(t,x)$', fontsize=10)

    fig.colorbar(h, ax=ax[1])

    # divider = make_axes_locatable(ax[2])
    #
    # ax_cb = divider.append_axes("right", size="5%", pad=0.05)
    # fig.add_axes(ax_cb)


    h = ax[2].imshow(y_residue_grid.T, interpolation='nearest', cmap='rainbow', extent=extent,
                 origin='lower', aspect='auto', norm=matplotlib.colors.SymLogNorm(linthresh=0.03, vmin=0.0, vmax=1.0))

    ax[2].set_xlabel('$t$')
    ax[2].set_ylabel('$x$')
    ax[2].set_title("Absolute error " + r'$u(t,x)$', fontsize=10)

    # plt.colorbar(h, cax=ax_cb)
    # ax_cb.yaxis.tick_right()
    # ax_cb.yaxis.set_tick_params()

    fig.colorbar(h, ax=ax[2], extend='max')

    plt.show()

    savefig = True
    if savefig:
        fig.savefig(model_dir + f"Burgers(nu={nu}).png")

if __name__ == "__main__":


    # visualize_Burgers()

    # config = {"nu": 1.0, "net_width": 20, "net_depth": 3, "num_domain": 3000, "num_boundary": 100,
    #           "num_initial": 200, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000}

    # config = {"nu": 0.1, "net_width": 20, "net_depth": 3, "num_domain": 3000, "num_boundary": 100,
    #           "num_initial": 200, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000}

    # cfg.set_random_seed(20240522)
    # config = {"nu": 0.01, "net_width": 20, "net_depth": 3, "num_domain": 3000, "num_boundary": 100,
    #           "num_initial": 200, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000,
    #           "anchors": False, "loss_weight": [1, 1, 1]}

    cfg.set_random_seed(0)


    config = {"nu": 0.01, "net_width": 50, "net_depth": 4, "num_domain": 5000, "num_boundary": 200,
              "num_initial": 400, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000,
              "anchors": True, "loss_weight": [1, 1, 1]} # 1.72e-05, 7.77e-08, 2.90e-06
    # Mean residual: 0.02261352204543987, mse: 0.0042043270314584555, L2 relative error: 0.10586300650589961, max absolute error: 1.183180422901337

    # config = {"nu": 0.1, "net_width": 20, "net_depth": 3, "num_domain": 3000, "num_boundary": 100,
    #           "num_initial": 200, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000,
    #           "anchors": True, "loss_weight": [1, 1, 1]} # 4.97e-05, 1.07e-06, 3.52e-06
    # Mean residual: 0.0048254707689831195,mse: 6.577292276269824e-07,L2 relative error: 0.0014637308579079065,max absolute error: 0.004075471180629897

    # config = {"nu": 1.0, "net_width": 20, "net_depth": 3, "num_domain": 3000, "num_boundary": 100,
    #           "num_initial": 200, "train_distribution": "uniform", "adam_iterations": 20000, "lbfgs_iterations": 20000,
    #           "anchors": True, "loss_weight": [1, 1, 1]} # 3.30e-05, 5.02e-06, 3.86e-06

    # Mean residual: 0.00400377611039118, mse: 7.821458512891245e-07, L2 relative error: 0.0031347396040029823, max absolute error: 0.0054061545590850385

    train_Burgers(config)

    test_Burgers(config)

    pass
