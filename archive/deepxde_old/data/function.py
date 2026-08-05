from .data import Data
from ..utils import run_if_any_none, run_if_all_none
import numpy as np
from .. import config
import torch
import scipy.spatial.kdtree as kdtree

class Function(Data):
    """Approximate a function via a network.

    Args:
        geometry: The domain of the function. Instance of ``Geometry``.
        function: The function to be approximated. A callable function takes a NumPy array as the input and returns the
            a NumPy array of corresponding function values.
        num_train (int): The number of training points sampled inside the domain.
        num_test (int). The number of points for testing.
        train_distribution (string): The distribution to sample training points. One of the following: "uniform"
            (equispaced grid), "pseudo" (pseudorandom), "LHS" (Latin hypercube sampling), "Halton" (Halton sequence),
            "Hammersley" (Hammersley sequence), or "Sobol" (Sobol sequence).
        online (bool): If ``True``, resample the pseudorandom training points every training step, otherwise, use the
            same training points.
    """

    def __init__(
        self,
        geometry,
        function,
        num_train,
        num_test,
        train_distribution="uniform",
        online=False,
    ):
        self.geom = geometry
        self.func = function
        self.num_train = num_train
        self.num_test = num_test
        self.dist_train = train_distribution
        self.online = online

        if online and train_distribution != "pseudo":
            print("Warning: Online learning should use pseudorandom sampling.")
            self.dist_train = "pseudo"

        self.train_x, self.train_y = None, None
        self.test_x, self.test_y = None, None

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None):
        losses = loss_fn(targets, outputs)
        return losses

    # batch size is not used. all data is used together
    def train_next_batch(self, batch_size=None):
        if self.train_x is None or self.online:
            if self.dist_train == "uniform":
                self.train_x = self.geom.uniform_points(self.num_train, boundary=True).astype(config.real(np))
            else:
                self.train_x = self.geom.random_points(
                    self.num_train, random=self.dist_train
                ).astype(config.real(np))
            self.train_y = self.func(self.train_x)
        return self.train_x, self.train_y

    @run_if_any_none("test_x", "test_y")
    def test(self):
        self.test_x = self.geom.uniform_points(self.num_test, boundary=True).astype(config.real(np))
        self.test_y = self.func(self.test_x)
        return self.test_x, self.test_y

class ParamFunction(Function):
    def __init__(
            self,
            geometry,
            paramdomain,
            param_function,
            num_train,
            num_test,
            num_params, # maximum number of parameters
            train_distribution="uniform",
            online=False,
            x_params_fixed=None, # anchors for parameters
            param_select_strategy = "fixed", # "uniform", "fixed", "fixed_random", "active", "active_replay"
            max_replay_num_params = None
    ):
        self.max_replay_num_params = max_replay_num_params
        super().__init__(geometry, param_function, num_train, num_test, train_distribution, online)
        self.paramdomain = paramdomain

        self.x_corrds = None
        self.x_corrds_sparse = None
        self.x_corrds_test = None
        if self.dist_train == "uniform":
            self.x_corrds = self.geom.uniform_points(self.num_train, boundary=True).astype(config.real(np))
            self.x_corrds_sparse = self.geom.uniform_points(int(self.num_train / 10), boundary=True).astype(config.real(np))
        else:
            self.x_corrds = self.geom.random_points(self.num_train).astype(config.real(np))
            self.x_corrds_sparse = self.geom.random_points(int(self.num_train / 10)).astype(config.real(np))
        self.x_corrds_test = self.geom.uniform_points(self.num_test, boundary=True).astype(config.real(np))

        self.param_select_strategy = param_select_strategy  # strategy to select parameter points
        self.num_params = num_params # maximum number of parameters
        self.x_params_fixed = None if x_params_fixed is None else x_params_fixed.astype(config.real(np))


        self.x_params = None # parameter points used
        self.x_param_loss_dict = {} # loss for each parameter point
        self.x_param_coords_dict = {} # coordinates points for each parameter point
        self.x_param_loss_weight_dict = {}
        self.x_param_loss_weight = None
        self.x_param_replay = set() # replayed parameter points
        self.active_search_result = None
        self.loss_transform = False
        if self.param_select_strategy in ["active_cl", "active_cl_replay"]:
            grid_points = self.paramdomain.grid_points.astype(config.real(np))
            self.kdtree = kdtree.KDTree(grid_points)
        else:
            self.kdtree = None

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None, add_weight=False):
        if add_weight:
            losses = loss_fn(targets, outputs, weight=torch.as_tensor(self.x_param_loss_weight))
        else:
            losses = loss_fn(targets, outputs, weight=None)
        return losses

    def losses_train(self, targets, outputs, loss_fn, inputs, model, aux=None):
        """Return a list of losses for training dataset, i.e., constraints."""
        return self.losses(targets, outputs, loss_fn, inputs, model, aux=aux, add_weight=True)

    def losses_test(self, targets, outputs, loss_fn, inputs, model, aux=None):
        """Return a list of losses for test dataset, i.e., constraints."""
        return self.losses(targets, outputs, loss_fn, inputs, model, aux=aux, add_weight=False)

    def combine_corrds_with_params(self, x, x_params): # x_params: 2d array
        x_corrds_with_params = np.empty((0, x.shape[1] + x_params.shape[1]), dtype=config.real(np))
        num_x_corrds = x.shape[0]
        num_x_params = x_params.shape[0] # many x_params
        for i in range(num_x_params):
            x_corrds_with_param = np.hstack((x, np.tile(x_params[i], (num_x_corrds, 1))))
            x_corrds_with_params = np.vstack((x_corrds_with_params, x_corrds_with_param))
        return x_corrds_with_params

    # sum up x_param_coords_dict
    # key: tuple, like (0.1) or (0.1, 0.01)
    def sum_x_param_coords(self, x_param_coords_dict):

        x_param_loss_weight_list = []
        x_corrds_with_params_list = []
        for x_param, x_coords in x_param_coords_dict.items():
            x_param_np = tuple2np(x_param)
            x_param_np = x_param_np[np.newaxis, :].astype(config.real(np))
            x_corrds_with_param = np.hstack((x_coords, np.tile(x_param_np, (x_coords.shape[0], 1))))
            x_corrds_with_params_list.append(x_corrds_with_param)
            if x_param in self.x_param_loss_weight_dict:
                x_param_loss_weight = np.ones((x_coords.shape[0],1), dtype=config.real(np)) * self.x_param_loss_weight_dict[x_param]
            else:
                x_param_loss_weight = np.ones((x_coords.shape[0], 1), dtype=config.real(np))
            x_param_loss_weight_list.append(x_param_loss_weight)

        x_corrds_with_params = np.vstack(x_corrds_with_params_list)

        self.x_param_loss_weight = np.vstack(x_param_loss_weight_list)

        return x_corrds_with_params

    def set_x_param_loss_weight(self):
        losses = np.zeros((self.x_params.shape[0], 3), dtype=config.real(np))
        for i in range(self.x_params.shape[0]):
            x_param = self.x_params[i,:]
            loss_history = self.x_param_loss_dict[np2tuple(x_param)]
            if len(loss_history) > 1:
                cur_loss = loss_history[-1]
                last_loss = loss_history[-2]
            else:
                cur_loss = loss_history[-1]
                last_loss = None
            losses[i, 0] = cur_loss
            losses[i, 1] = last_loss

        exp_coeff = config.exp_coeff  # 越大，对loss大的施加越大的weight
        exp_coeff_dynamic = config.exp_coeff_dynamic  # 越大，对loss下降速率越敏感
        losses[:, 2] = losses[:, 0] / np.sum(losses[:, 0])   # 归一化的loss

        if config.loss_weight_func is not None:
            loss_weight = config.loss_weight_func(self.x_params)
        else:
            loss_weight = np.ones((losses.shape[0], 1), dtype=config.real(np))

        if len(loss_history) > 1:
            loss_weight = loss_weight * np.exp(
                exp_coeff_dynamic * (losses[:, 1] - losses[:, 0]) / (losses[:, 1] + losses[:, 0])) * np.exp(exp_coeff * losses[:, 2])
        else:
            loss_weight = loss_weight * np.exp(exp_coeff * losses[:, 2])

        loss_weight = loss_weight / np.sum(loss_weight) * losses.shape[0]  # 归一化
        loss_weight_dict = {}
        for i in range(self.x_params.shape[0]):
            x_param = self.x_params[i, :]
            loss_weight_dict[np2tuple(x_param)] = loss_weight[i]

        self.x_param_loss_weight_dict = loss_weight_dict

    # update the data used
    @run_if_all_none("train_x", "train_y")
    def train_next_batch(self, batch_size=None):

        self.loss_transform = False
        if self.param_select_strategy == "uniform":
            self.x_params = self.paramdomain.uniform_grid_points(self.num_params).astype(config.real(np))
            self.x_param_coords_dict = {}
            for i in range(self.x_params.shape[0]):
                x_param = self.x_params[i,:]
                self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0

        elif self.param_select_strategy == "fixed":
            self.x_params = self.x_params_fixed
            self.x_param_coords_dict = {}
            for i in range(self.x_params.shape[0]):
                x_param = self.x_params[i,:]
                self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0

        # random sample every several iterations?
        elif self.param_select_strategy == "fixed_random":
            random_param_num = self.num_params - self.x_params_fixed.shape[0]
            assert random_param_num > 0
            random_x_params = self.paramdomain.random_grid_points(random_param_num).astype(config.real(np))
            self.x_params = np.vstack((self.x_params_fixed, random_x_params))
            self.x_param_coords_dict = {}
            for i in range(self.x_params.shape[0]):
                x_param = self.x_params[i,:]
                self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0

        elif self.param_select_strategy == "active_greedy" or self.param_select_strategy == "active_cl":
            if self.x_params is None: # initialize
                self.x_params = self.paramdomain.get_corner_points().astype(config.real(np))
                self.x_param_coords_dict = {}
                for i in range(self.x_params.shape[0]):
                    x_param = self.x_params[i, :]
                    self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                    self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0
            else:
                print("x_params: ", x_params2str(self.x_params))
                if len(self.x_params) < self.num_params:
                    search_result = self.active_search_result
                    new_x_params = search_result[0][0]
                    if new_x_params is not None:
                        print("new_x_params: ", new_x_params)
                        self.x_param_coords_dict[new_x_params] = self.x_corrds
                        self.x_params = np.vstack((self.x_params, tuple2np(new_x_params)))
                else:
                    print("num of x_params reach the limit, no new x_params added.")
                if self.param_select_strategy == "active_cl":
                    self.set_x_param_loss_weight()
                    print_loss_weight(self.x_params, self.x_param_loss_weight_dict, self.x_param_loss_dict)

        elif self.param_select_strategy == "active_greedy_replay" or self.param_select_strategy == "active_cl_replay":
            if self.x_params is None: # initialize
                self.x_params = self.paramdomain.get_corner_points().astype(config.real(np))
                self.x_param_coords_dict = {}
                for i in range(self.x_params.shape[0]):
                    x_param = self.x_params[i, :]
                    self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                    self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0
            else:
                if len(self.x_params) < self.num_params:
                    print("x_params: ", x_params2str(self.x_params))
                    search_result = self.active_search_result
                    new_x_params = search_result[0][0]
                    if new_x_params is not None:
                        print("new_x_params: ", new_x_params)
                        self.x_param_coords_dict[new_x_params] = self.x_corrds
                        self.x_params = np.vstack((self.x_params, tuple2np(new_x_params)))
                    if len(self.x_params) == self.num_params - 1:
                        self.loss_transform = True
                elif len(self.x_params) < self.max_replay_num_params: # len(self.x_params) == self.num_params, start to replay
                    print("x_params: ", x_params2str(self.x_params))
                    self.loss_transform = True
                    search_result = self.active_search_result
                    # 参数分3种：未加入的，加入的非回放，加入的回放
                    assert search_result[0][0] is not None
                    # 从外部选择新点：
                    # 如果未加入的loss大于回放的loss最大点loss，且大于不回放的loss最小点loss，则加入新点
                    if search_result[0][1] > search_result[2][1] and search_result[0][1] > search_result[1][1]:
                        replayed_x_param = search_result[2][0]
                        new_x_params = search_result[0][0]
                        print("new_x_params: ", new_x_params)
                        print("replayed_x_param: ", replayed_x_param)
                        self.x_params = np.vstack((self.x_params, tuple2np(new_x_params))) # 加入新点
                        self.x_param_coords_dict[new_x_params] = self.x_corrds
                        self.x_param_coords_dict[replayed_x_param] = self.x_corrds_sparse
                        self.x_param_replay.add(replayed_x_param)
                    # 否则，进行内部调整，不管外部新点了，确实没必要增加新点了
                    elif search_result[2][1] < search_result[1][1]:
                        replayed_x_param = search_result[2][0]
                        new_x_params = search_result[1][0]
                        print("no new param points added, but adjust in x_params")
                        self.x_param_coords_dict[new_x_params] = self.x_corrds
                        self.x_param_coords_dict[replayed_x_param] = self.x_corrds_sparse
                        self.x_param_replay.add(replayed_x_param)
                        self.x_param_replay.remove(new_x_params)
                    else:
                        print("no better x_params found, no new x_params added.")
                else:
                    # 不调整
                    print("num of x_params reach the max replay limit, no new x_params added.")
                if self.param_select_strategy == "active_cl_replay":
                    self.set_x_param_loss_weight()
                    print_loss_weight(self.x_params, self.x_param_loss_weight_dict, self.x_param_loss_dict)

        self.train_x = self.sum_x_param_coords(self.x_param_coords_dict)
        self.train_y = self.func(self.train_x)

        return self.train_x, self.train_y

    @run_if_any_none("test_x", "test_y")
    def test(self):
        self.test_x = self.combine_corrds_with_params(self.x_corrds_test, self.x_params) # x_params changes during training
        self.test_y = self.func(self.test_x)
        return self.test_x, self.test_y

    def resample_train_points(self):
        self.train_x, self.train_y = None, None
        self.train_next_batch()
        self.test_x, self.test_y = None, None
        self.test()

    def soln(self, x):
        return self.func(x)

    def get_param_sample_num_dict(self):
        param_sample_num_dict = {}
        for x_param in self.x_param_coords_dict.keys():
            param_sample_num_dict[x_param] = self.x_param_coords_dict[x_param].shape[0]

        return param_sample_num_dict

def np2tuple(x, precison='%.4e'):
    _list = x.tolist()
    _list = [precison % x for x in _list]
    _tuple = tuple(_list)
    return _tuple

def tuple2np(x, precison=6):
    _np = np.array(x, dtype=config.real(np))
    _np = np.around(_np, precison)
    return _np

def x_params2str(x, precison='%.4e'):
    _list = x.tolist()
    # _list.sort()
    str_list = [[precison % x for x in y] for y in _list]
    return str_list

def print_loss_weight(x_params, x_param_loss_weight_dict, x_param_loss_dict):
    loss_weight = np.zeros((x_params.shape[0],))
    for i in range(x_params.shape[0]):
        loss_weight[i] = x_param_loss_weight_dict[np2tuple(x_params[i,:])]
    print("loss_weight: ", loss_weight)

    loss = np.zeros((x_params.shape[0],))
    for i in range(x_params.shape[0]):
        loss_list = x_param_loss_dict[np2tuple(x_params[i,:])]
        loss[i] = loss_list[-1]
    print("loss: ", loss)