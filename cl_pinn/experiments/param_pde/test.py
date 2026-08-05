import numpy as np
import deepxde as dde
import random, torch, os
import scipy.spatial.kdtree as kdtree

class TestClass:
    def __init__(self):
        self.a: int
        self.b: int = 1

if __name__ == "__main__":

    # value = np.array([[1, 2], [3, 4], [5, 6]])
    # key = list([7,8,9])
    # dict = {}
    # dict[key] = value
    #
    # for key, value in dict.items():
    #     print(key)
    #     print(value)

    # arr = np.array([[1, 2, 3, 4, 5, 6]])
    # print(arr)
    # print(arr.tolist())
    #
    # arr2 = arr[-1].tolist()
    #
    # print(arr2)
    # print(np.array(arr2))
    # print(np.array(arr2)[np.newaxis, :])

    # paramdomain = dde.geometry.Parameter1D(0.001, 1)
    # paramdomain_grid_points = np.hstack(
    #     (np.linspace(0.001, 0.009, 9), np.linspace(0.01, 0.09, 9), np.linspace(0.1, 1, 10)))[:, np.newaxis]

    # paramdomain.set_grid_points(paramdomain_grid_points)
    # paramdomain_random_grid_points = paramdomain.random_grid_points(10)

    # d = {"a":1, "b":2}
    # l = list(d.keys())

    # params = np.hstack((np.linspace(0.001, 0.009, 9), np.linspace(0.01, 0.09, 9), np.linspace(0.1, 1, 10)))[:, np.newaxis]
    # params = np.hstack((params, params))
    # param = params[0,:]
    # param2 = params[0,0:1]
    # param3 = params[0,0]
    # param4 = params[0]

    # x_param = (0.1,)
    # x_param = (0.1, 0.2)
    # x_param_np = np.array(x_param)[np.newaxis, :]

    # x_range = 5
    # param_range = 1
    # geom = dde.geometry.Rectangle((-x_range, -x_range), (x_range, x_range))
    # paramdomain = dde.geometry.Parameter1D(0.001, 1.0)
    # num_train = 200
    # num_test = 100
    # num_params = 3
    # data = dde.data.ParamFunction(geom, paramdomain, lambda x: x, num_train, num_test, num_params,
    #                               train_distribution="uniform", online=False, x_params_fixed=None,
    #                               param_select_strategy='fixed')

    # item = (0.1, 0.2)
    # item_np = np.array(item)[np.newaxis, :]
    #
    # bcs_count = 3
    # num_bcs = [0 for i in range(bcs_count)]

    # param = np.array([0.1, 0.2])
    # params = np.array([[0.1, 0.2], [0.3, 0.4]])
    # print(param.tolist() in params.tolist())
    # datapath = "./Poisson/poisson_3d.dat"
    # ref_data = np.loadtxt(datapath, comments="%").astype(np.float32)

    # _dict = {(0.01, 0.1): 1, (0.02, 0.2): 2}
    # print((0.01,) in _dict)
    # print((0.0100, 1e-1) in _dict)
    # print(( round(0.0100000123, 4), round(0.1000012, 4)) in _dict)

    # f = 0.012345
    # print("%.4e" % f)
    # print(np.format_float_scientific(f, precision=4))
    # s = str(True)
    # ss = str([1,2,2])

    # x = np.linspace(0, 1, 11)
    # y = np.linspace(0, 25, 11)
    # x_y = np.array(np.meshgrid(x, y)).T.reshape(-1, 2)
    # tree = kdtree.KDTree(x_y)
    # point = np.array([0.5, 12.5])
    # dist, idx = tree.query(point, k=5)
    # print(dist)
    # print(idx)
    # print(x_y[idx])
    # pass

    # a = torch.from_numpy(np.array([[1.], [2.]]))
    # b = torch.from_numpy(np.array([[4.], [5.]]))
    # import deepxde.losses as losses_module
    # loss_fn = losses_module.get("mean l2 relative error")
    # import deepxde.metrics as metrics_module
    # loss_fn2 = metrics_module.l2_relative_error
    # loss_fn3 = metrics_module.mean_l2_relative_error
    # c = loss_fn(a, b)
    # d = loss_fn2(a, b)
    # e = loss_fn3(a, b)
    # print(c)
    # print(d)
    # print(e)

    test_cls = TestClass()
    # test_cls.a = 0.1
    print(test_cls.a)
    print(test_cls.b)
    pass