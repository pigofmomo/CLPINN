import os
import matplotlib.pyplot as plt
# import matplotlib

import torch.cuda

import deepxde as dde
from cl_pinn.training import IterationConfiguredModel
import numpy as np
from matplotlib import cm
import sys

sys.path.append("../")


def Schaffer(X, a=0.01):
    x1, x2 = X[:, 0:1], X[:, 1:2]
    x = np.square(x1) + np.square(x2)
    y = (np.sin(x) - 0.5) / np.square(1 + a * x)
    # y = (np.square(np.sin(np.sqrt(x))) - 0.5) / np.square(1 + a * x)
    return y


def visualize_Schaffer(x_range, a, savefig=None):
    X1 = np.arange(-x_range, x_range, 0.01)
    X2 = np.arange(-x_range, x_range, 0.01)
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    X = np.vstack((np.ravel(X1_grid), np.ravel(X2_grid))).T
    Y = Schaffer(X, a)
    Y_grid = Y.reshape(X1_grid.shape)

    plt.style.use("_mpl-gallery")
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X1_grid, X2_grid, Y_grid, cmap=cm.coolwarm, rcount=100, ccount=100
    )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Schaffer (a={a})")
    fig.colorbar(surf, shrink=0.5, aspect=5)

    plt.show()
    if savefig:
        fig.savefig(savefig)


def input_transform(range):
    def input_norm(X):
        X_norm = X.clone()
        X_norm[:, 0] = X[:, 0] / range[0]
        X_norm[:, 1] = X[:, 1] / range[1]
        return X_norm

    return input_norm


def get_func(a):
    def func(X):
        return Schaffer(X, a)

    return func


def train_Schaffer(config):

    a = config["a"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_train = config["num_train"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]
    train_distribution = config["train_distribution"]

    x_range = 5
    geom = dde.geometry.Rectangle((-x_range, -x_range), (x_range, x_range))
    num_test = config["num_test"]
    func = get_func(a)
    data = dde.data.Function(
        geom,
        func,
        num_train,
        num_test,
        train_distribution=train_distribution,
        online=False,
    )
    net = dde.nn.FNN([2] + [net_width] * net_depth + [1], "sin", "Glorot uniform")
    input_norm = input_transform([x_range, x_range])
    net.apply_feature_transform(input_norm)
    model = IterationConfiguredModel(data, net)

    model.compile(
        "adam", lr=0.001, metrics=config["metrics"], loss_weights=config["loss_weights"]
    )

    losshistory, train_state = model.train(iterations=adam_iterations)
    train_time_adam = model.get_time_cost()
    model.compile(
        "L-BFGS-B", metrics=config["metrics"], loss_weights=config["loss_weights"]
    )
    losshistory, train_state = model.train(iterations=lbfgs_iterations)
    train_time_lbfgs = model.get_time_cost()

    save_path = (
        "./single_param/"
        + f"a_{a}_{net_width}_{net_depth}_num_train_{num_train}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"
    )
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    model.save(save_path)

    config["train_time_adam"] = train_time_adam
    config["train_time_lbfgs"] = train_time_lbfgs

    cuda_available = torch.cuda.is_available()
    config["cuda_summary"] = "cuda_unavailable"
    if cuda_available:
        device = torch.cuda.get_device_properties(0)
        memory_gib = device.total_memory / (1024 ** 3)
        config["cuda_summary"] = f"{device.name} | {memory_gib:.2f} GiB"

    dde.utils.saveplot(
        losshistory, train_state, issave=True, isplot=False, output_dir=save_path
    )
    dde.utils.saveconfig(config, save_path)

    pass


def test_Schaffer(config):

    a = config["a"]
    net_width = config["net_width"]
    net_depth = config["net_depth"]
    num_train = config["num_train"]
    adam_iterations = config["adam_iterations"]
    lbfgs_iterations = config["lbfgs_iterations"]

    model_dir = (
        "./single_param/"
        + f"a_{a}_{net_width}_{net_depth}_num_train_{num_train}_adam_{adam_iterations}_lbfgs_{lbfgs_iterations}/"
    )
    # model_file_name = "model-2023-12-31-19-53.pt"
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

    x_range = 5
    geom = dde.geometry.Rectangle((-x_range, -x_range), (x_range, x_range))
    num_test = config["num_test"]
    func = get_func(a)
    data = dde.data.Function(
        geom, func, num_train, num_test, train_distribution="uniform", online=False
    )
    net = dde.nn.FNN([2] + [net_width] * net_depth + [1], "sin", "Glorot uniform")
    input_norm = input_transform([x_range, x_range])
    net.apply_feature_transform(input_norm)
    model = IterationConfiguredModel(data, net)
    model.restore(model_path)

    X1 = np.arange(-x_range, x_range, 0.01)
    X2 = np.arange(-x_range, x_range, 0.01)
    X1_grid, X2_grid = np.meshgrid(X1, X2)
    X = np.vstack((np.ravel(X1_grid), np.ravel(X2_grid))).T
    Y_true = func(X)
    Y_true_grid = Y_true.reshape(X1_grid.shape)
    Y_pred = model.predict(X)
    Y_pred_grid = Y_pred.reshape(X1_grid.shape)

    mse = dde.metrics.get("MSE")
    max_abs_err = dde.metrics.get("max absolute error")
    mape = dde.metrics.get("MAPE")
    mse_value = mse(Y_true_grid, Y_pred_grid)
    max_abs_err_value = max_abs_err(Y_true_grid, Y_pred_grid)
    mape_value = mape(Y_true_grid, Y_pred_grid)
    print("MSE:", mse_value, "max_abs_err:", max_abs_err_value, "mape:", mape_value)

    fig, axs = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={"projection": "3d"})
    axs[0].plot_surface(
        X1_grid, X2_grid, Y_pred_grid, cmap=cm.coolwarm, rcount=500, ccount=500
    )
    axs[0].title.set_text("Predicted")
    axs[1].plot_surface(
        X1_grid, X2_grid, Y_true_grid, cmap=cm.coolwarm, rcount=500, ccount=500
    )
    axs[1].title.set_text("True")
    axs[2].plot_surface(
        X1_grid,
        X2_grid,
        np.abs(Y_true_grid - Y_pred_grid),
        cmap=cm.coolwarm,
        rcount=500,
        ccount=500,
    )
    axs[2].title.set_text("Absolute error")
    fig.suptitle(
        f"Schaffer (a={a}), MSE={mse_value:.2e}, max_abs_err={max_abs_err_value:.2e}, mape={mape_value:.2e}"
    )

    savefig = True
    if savefig:
        fig.savefig(model_dir + f"Schaffer(a={a}).png")

    # fig2, ax2 = plt.subplots()
    # ax2.scatter(train_state.X_train[:, 0], train_state.X_train[:, 1])
    # ax2.scatter(train_state.X_test[:, 0], train_state.X_test[:, 1])
    # ax2.legend(["Train data", "Test data"])

    plt.show()


if __name__ == "__main__":
    # a = 0.001
    # visualize_Schaffer(x_range=5, a=a, savefig=f"Schaffer_a={a}.png")

    config = {
        "a": 0.001,
        "net_width": 50,
        "net_depth": 4,
        "num_train": 10000,
        "num_test": 1000,
        "train_distribution": "uniform",
        "adam_iterations": 10000,
        "lbfgs_iterations": 10000,
        "metrics": ["l2 relative error", "MAPE", "max absolute error"],
        "loss_weights": None,
    }

    # train_Schaffer(config)

    test_Schaffer(config)

    pass

# %%
