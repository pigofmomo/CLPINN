import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, ScalarFormatter, LogFormatter
matplotlib.use('Agg')


# 不同参数下的测试误差分布图（mse, l2) + 表格, 有1d和2d和4d

# bayesian + replay的过程图

# loss 下降曲线
# 有的有多个train loss
def plot_loss_curve(path, save_path, legend):
    loss = np.loadtxt(path)
    for i in range(len(legend)):
        plt.plot(loss[:, 0], loss[:, i+1])
        plt.xlabel("Epoch")
        plt.ylabel("Train Loss")
        plt.yscale("log")
        plt.title("Loss Curve")
        plt.legend(legend)
    plt.show()
    plt.savefig(save_path)

# 多种方法的test error分布图
def plot_error_distribution1d(path, save_path, param_name, metrics, legend=None, x_log=False, y_log=False):
    # metrics: [row, name]
    error = np.loadtxt(path)
    x = np.around(error[:-1, 0],3)
    colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'yellow', 'black']
    for k in range(len(metrics)):
        m = metrics[k][0]
        if isinstance(m, list):
            fig, ax = plt.subplots()
            for i in range(len(m)):
                y = error[:-1, m[i]]
                y = np.around(y, 8)
                ax.plot(x, y, color=colors[i], label=legend[i])
                ax.scatter(x, y, color=colors[i], s=5)
            plt.legend()
        else:
            y = error[:-1, metrics[k][0]]
            y = np.around(y, 8)
            fig, ax = plt.subplots()
            ax.plot(x, y, label='Error Distribution', color='blue')
            ax.scatter(x, y, color='red', label='Evaluation Points', s=5)
        ax.set_xlabel(param_name)
        ax.set_ylabel('error')
        ax.set_title(metrics[k][1])
        if x_log:
            ax.set_xscale('log')
        if y_log:
            ax.set_yscale('log')
        plt.show()
        plt.savefig(save_path + "/error_distribution_" + metrics[k][1] + ".png")
    pass

def plot_error_distribution2d(path, save_path, param_name, metrics, red_dots=False):
    # metrics: [row, name]
    error = np.loadtxt(path)
    error = error[:-1,:]
    x1 = np.around(error[:-1, 0],3)
    x2 = np.around(error[:-1, 1],3)
    unique_x1 = np.unique(x1)
    unique_x2 = np.unique(x2)
    assert unique_x1.shape[0] * unique_x2.shape[0] == error.shape[0]
    for k in range(len(metrics)):
        y = error[:, metrics[k][0]]
        y = np.around(y, 4)
        y_grid = y.reshape(unique_x1.shape[0], unique_x2.shape[0])
        fig, ax = plt.subplots(figsize=(4, 8))
        fig.subplots_adjust(left=0.1, right=0.8, top=0.9, bottom=0.1)
        ax.set_xticks(np.arange(len(unique_x2)), labels=unique_x2)
        ax.set_yticks(np.arange(len(unique_x1)), labels=unique_x1)
        im = ax.imshow(y_grid)
        cbar = ax.figure.colorbar(im, ax=ax)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
                 rotation_mode="anchor")
        ax.set_xlabel(param_name[0])
        ax.set_ylabel(param_name[1])
        ax.set_title(metrics[k][1])
        # if red_dots:
        #     x_points = [1, 1, 1, 3, 3, 3, 5, 5, 5]  # x 坐标（基于列）
        #     y_points = [1, 10, 19, 1, 10, 19, 1, 10, 19]  # y 坐标（基于行）
        #     x_points_centered = np.array(x_points) - 1
        #     y_points_centered = np.array(y_points) - 1
        #     ax.plot(x_points_centered, y_points_centered, 'ro', markersize=10)
        plt.show()
        plt.savefig(save_path + "/error_distribution_" + metrics[k][1] + ".png")

    # plt.colorbar().set_ticks(LogLocator())
    # plt.colorbar().set_ticklabels(ScalarFormatter())


def plot_error_distribution4d(path, save_path, param_name, params_select, metrics):
    error = np.loadtxt(path)
    error = error[:-1, :]
    x1 = np.around(error[:, 0], 3)
    x2 = np.around(error[:, 1], 3)
    x3 = np.around(error[:, 2], 3)
    x4 = np.around(error[:, 3], 3)
    # unique_x1 = np.unique(x1)
    # unique_x2 = np.unique(x2)
    unique_x3 = np.unique(x3)
    unique_x4 = np.unique(x4)
    params_select = np.around(params_select, 3)
    for k in range(len(metrics)):
        y = error[:, metrics[k][0]]
        y = np.around(y, 8)
        fig, ax = plt.subplots(1,params_select.shape[0], figsize=(2*params_select.shape[0], 3))
        for p_idx in range(params_select.shape[0]):
            x1_val = params_select[p_idx, 0]
            x2_val = params_select[p_idx, 1]
            y_grid = np.zeros((unique_x3.shape[0], unique_x4.shape[0]))
            for x3_idx in range(unique_x3.shape[0]):
                for x4_idx in range(unique_x4.shape[0]):
                    x3_val = unique_x3[x3_idx]
                    x4_val = unique_x4[x4_idx]
                    # row = np.where((x1[:]==x1_val) & (x2[:]==x2_val) & (x3[:]==unique_x3[x3_idx]) & (x4[:]==unique_x4[x4_idx]))
                    row = np.where((x1[:] == x1_val) & (x2[:] == x2_val) & (x3[:] == x3_val) & (x4[:] == x4_val))
                    row1 = np.where((x1[:] == x1_val))
                    row2 = np.where((x2[:] == x2_val))
                    row3 = np.where((x3[:] == x3_val))
                    row4 = np.where((x4[:] == x4_val))
                    y_grid[x3_idx, x4_idx] = y[row]
            im = ax[p_idx].imshow(y_grid)
            font_size = 10
            ax[p_idx].set_xticks(np.arange(len(unique_x4)), labels=unique_x4)
            ax[p_idx].set_yticks(np.arange(len(unique_x3)), labels=unique_x3)
            ax[p_idx].set_title(f"{param_name[0]}: {x1_val.astype(float)}, {param_name[1]}: {x2_val.astype(float)}", fontsize=font_size)
            ax[p_idx].set_xlabel(param_name[3], fontsize=font_size)
            ax[p_idx].set_ylabel(param_name[2], fontsize=font_size)
            plt.setp(ax[p_idx].get_xticklabels(), rotation=45, ha="right",
                     rotation_mode="anchor")

        cbar_ax = fig.add_axes([0.1, 0.1, 0.8, 0.03])
        cbar = fig.colorbar(im, cax=cbar_ax, ax=ax[:], orientation='horizontal', pad=0.2)
        cbar.ax.tick_params(labelsize=10)
        # cbar.ax.xaxis.set_major_formatter(LogFormatter(base=10))
        fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.2, wspace=0.7, hspace=0.5)
        # plt.suptitle(metrics[k][1])
        plt.show()
        plt.savefig(save_path + "/error_distribution_" + metrics[k][1] + ".png")


if __name__ == "__main__":
    # plot_loss_curve()

    plot_error_distribution2d()