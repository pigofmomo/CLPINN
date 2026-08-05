import deepxde as dde
from cl_pinn.training import IterationConfiguredModel
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from scipy.interpolate import griddata
import deepxde.config as cfg
from cl_pinn.paths import case_data_path

def pde(x, u, mu1, mu2, k, A):
    # k = 10
    # # mu=(1, 4)
    # mu = (2, 4)
    # mu1 = mu[0]
    # mu2 = mu[1]
    # A = 15

    u_xx = dde.grad.hessian(u, x, i=0, j=0)
    u_yy = dde.grad.hessian(u, x, i=1, j=1)

    def f(xy):
        x, y = xy[:, 0:1], xy[:, 1:2]
        return A * (mu1 ** 2 + x ** 2 + mu2 ** 2 + y ** 2) \
               * torch.sin(mu1 * torch.pi * x) * torch.sin(mu2 * torch.pi * y)

    return -(u_xx + u_yy) + k ** 2 * u - f(x)

def get_pde(mu1, mu2, k, A):
    def func(x, u):
        return pde(x, u, mu1, mu2, k, A)
    return func

def get_model(config):
    mu1 = config["mu1"]
    mu2 = config["mu2"]
    k = config["k"]
    A = config["A"]
    pde = get_pde(mu1, mu2, k, A)
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    train_distribution = config["train_distribution"]

    bbox = [-1, 1, -1, 1]
    # circ = [(0.5, 0.5, 0.2), (0.4, -0.4, 0.4), (-0.2, -0.7, 0.1), (-0.6, 0.5, 0.3)]
    # circ = []
    # circ = [(0.4, -0.4, 0.4)]

    geom = dde.geometry.Rectangle(xmin=[bbox[0], bbox[2]], xmax=[bbox[1], bbox[3]])
    # for i in range(len(circ)):
    #     disk = dde.geometry.Disk(circ[i][0:2], circ[i][2])
    #     geom = dde.geometry.csg.CSGDifference(geom, disk)

    # def boundary_rec(x, on_boundary):
    #     return on_boundary and (
    #                 np.isclose(x[0], bbox[0]) or np.isclose(x[0], bbox[1]) or np.isclose(x[1], bbox[2]) or np.isclose(
    #             x[1], bbox[3]))

    # def boundary_circle(x, on_boundary):
    #     return on_boundary and not boundary_rec(x, on_boundary)

    # bc_rec = dde.DirichletBC(geom, lambda x: 0.2, boundary_rec, component=0)
    # bc_circ = dde.DirichletBC(geom, lambda x: 1.0, boundary_circle, component=0) # circle的loss有点大
    
    # 8192, 2048
    # data = dde.data.PDE(geom, pde, [bc_rec, bc_circ], num_domain=8000, num_boundary=3000)
    # data = dde.data.PDE(geom, pde, bc_rec, num_domain=5000, num_boundary=1000)
    data = dde.data.PDE(geom, pde, [], num_domain=num_domain, train_distribution=train_distribution)

    layer_size = [2] + [net_width]*net_depth + [1]
    activation = "sin"
    initializer = "Glorot normal"
    net = dde.nn.FNN(layer_size, activation, initializer)
    net.apply_output_transform(output_transform)

    model = IterationConfiguredModel(data, net)

    return model

# out = NN(x)(x-1)(x+1)(y-1)(y+1) + 0.2
def output_transform(x, y):
    return (x[:, 0:1]**2 - 1) * (x[:, 1:2]**2 - 1) * y + 0.2

def train_poisson2d(config):
    # loss_weight = [100, 1, 1]
    # loss_weight = [1, 10]
    # loss_weight = None
    mu1 = config["mu1"]
    mu2 = config["mu2"]
    k = config["k"]
    A = config["A"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]


    model = get_model(config)
    model.compile("adam", lr=0.001)
    losshistory, train_state = model.train(epochs=adam_iterations)
    train_time_adam = model.get_time_cost()

    model.compile("L-BFGS-B")
    losshistory, train_state = model.train(epochs=lbfgs_iterations)
    train_time_lbfgs = model.get_time_cost()

    save_path = "./single_param/" + f"mu1_{mu1:.2e}_mu2_{mu2:.2e}_k_{k:.2e}_A_{A:.2e}_layers_{net_width}_{net_depth}_num_domain_{num_domain}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"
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


def test_poisson2d(config):
    mu1 = config["mu1"]
    mu2 = config["mu2"]
    k = config["k"]
    A = config["A"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_domain = config["num_domain"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    model_dir = "./single_param/" + f"mu1_{mu1:.2e}_mu2_{mu2:.2e}_k_{k:.2e}_A_{A:.2e}_layers_{net_width}_{net_depth}_num_domain_{num_domain}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"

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

    model = get_model(config)
    model.restore(model_path)
    pde = get_pde(mu1, mu2, k, A)

    # 'poisson2d_', num2str(mu1, '%.2e'), '_', num2str(mu2, '%.2e'), '_', num2str(k, '%.2e'), '_', num2str(A, '%.2e'), '.txt'
    datapath = case_data_path(
        "poisson",
        "poisson2d_%.2e_%.2e_%.2e_%.2e.txt" % (mu1, mu2, k, A),
    )
    data = np.loadtxt(datapath, comments="%",encoding='utf-8').astype(cfg.real(np)) # [n,3]

    # col_points = model.data.train_points()
    # bc_points = model.data.bc_points()
    # plt.scatter(col_points[:, 0], col_points[:, 1], c='b', s=1, label='Collocation Points')
    # plt.scatter(bc_points[:, 0], bc_points[:, 1], c='r', s=1, label='Boundary Points')
    #
    # plt.show()

    x = np.linspace(-1.0, 1.0, 100)
    y = np.linspace(-1.0, 1.0, 100)
    X, Y = np.meshgrid(x, y)
    X_star = np.hstack((X.flatten()[:, None], Y.flatten()[:, None]))

    U_true = griddata(data[:, 0:2], data[:, 2], X_star, method='cubic')
    U_true_grid = U_true.reshape(X.shape)
    U_pred = model.predict(X_star)
    U_pred_grid = U_pred.reshape(X.shape)

    error_mse = dde.metrics.mean_squared_error(U_true_grid, U_pred_grid)
    error_l2_relative = dde.metrics.l2_relative_error(U_true_grid, U_pred_grid)
    error_max_absolute_error = dde.metrics.max_absolute_error(U_true_grid, U_pred_grid)
    f = model.predict(X_star, operator=pde)
    print('Mean Squared Error:', error_mse)
    print('L2 Relative Error:', error_l2_relative)
    print('Max Absolute Error:', error_max_absolute_error)
    print("mean pde residue:", np.mean(np.abs(f)))

    fig, axs = plt.subplots(1, 3, figsize=(18, 4))
    extent = (-1.0, 1.0, -1.0, 1.0)

    h = axs[0].imshow(U_pred_grid, interpolation='nearest', cmap='rainbow', extent=extent,
                   origin='lower', aspect='auto')

    # circ = [(0.5, 0.5, 0.2), (0.4, -0.4, 0.4), (-0.2, -0.7, 0.1), (-0.6, 0.5, 0.3)]
    # circ = []
    # circ = [(0.4, -0.4, 0.4)]
    # for c in circ:
    #     circle = plt.Circle((c[0], c[1]), c[2], color='black', fill=True, fc='white')
    #     axs[0].add_artist(circle)

    axs[0].set_xlabel(r'$x$')
    axs[0].set_ylabel(r'$y$')
    axs[0].legend(frameon=False, loc='best')
    axs[0].set_title(r'predicted $u(t,x)$', fontsize=10)
    fig.colorbar(h, ax=axs[0])
    # cbar = fig.colorbar(h, ax=axs[0])
    # cbar.ax.set_ylim([0, 3])

    h = axs[1].imshow(U_true_grid, interpolation='nearest', cmap='rainbow', extent=extent,
                   origin='lower', aspect='auto')


    axs[1].set_xlabel(r'$x$')
    axs[1].set_ylabel(r'$y$')
    axs[1].legend(frameon=False, loc='best')
    axs[1].set_title(r'true $u(t,x)$', fontsize=10)
    fig.colorbar(h, ax=axs[1])


    U_abs_res = np.abs(U_true_grid - U_pred_grid)
    h = axs[2].imshow(U_abs_res, interpolation='nearest', cmap='rainbow', extent=extent,
                      origin='lower', aspect='auto')

    axs[2].set_xlabel(r'$x$')
    axs[2].set_ylabel(r'$y$')
    axs[2].legend(frameon=False, loc='best')
    axs[2].set_title(r'res $u(t,x)$', fontsize=10)
    fig.colorbar(h, ax=axs[2])

    plt.show()

    fig.savefig(model_dir + f"possion2d(mu1={mu1} mu2={mu2} k={k} A={A}).png")

    pass
if __name__ == "__main__":

    conf = {"mu1": 2.0, "mu2": 4.0, "k": 5.0, "A": 5.0, "net_width": 30, "net_depth": 4, "num_domain": 5000, "train_distribution": "uniform", "adam_iterations": 10000, "lbfgs_iterations": 20000}

    train_poisson2d(conf)

    # test_poisson2d(conf)

    # loss到e-3就不错了
    pass
