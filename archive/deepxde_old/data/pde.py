import numpy as np
from .data import Data
from .. import backend as bkd
from .. import config
from ..utils import get_num_args, run_if_all_none
import torch
import scipy.spatial.kdtree as kdtree

class PDE(Data):
    def __init__(
        self,
        geometry,
        pde,
        bcs,
        num_domain=0,
        num_boundary=0,
        train_distribution="Hammersley",
        anchors=None,
        exclusions=None,
        solution=None,
        num_test=None,
        auxiliary_var_function=None,
    ):
        self.geom = geometry
        self.pde = pde
        self.bcs = bcs if isinstance(bcs, (list, tuple)) else [bcs]

        self.num_domain = num_domain
        self.num_boundary = num_boundary
        self.train_distribution = train_distribution

        self.anchors = None if anchors is None else anchors.astype(config.real(np))
        self.exclusions = exclusions

        self.soln = solution
        self.num_test = num_test

        self.auxiliary_var_fn = auxiliary_var_function

        self.train_x_all = None
        self.train_x_bc = None
        self.num_bcs = None

        # these include both BC and PDE points
        self.train_x, self.train_y = None, None
        self.test_x, self.test_y = None, None
        self.train_aux_vars, self.test_aux_vars = None, None

        self.train_next_batch()
        self.test()

    # calculate losses
    # 2 kinds of losses: supervised(IC, BC, data losses) and unsupervised(PDE loss)
    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None):

        outputs_pde = outputs
        f = [] # pde loss
        if self.pde is not None:
            if get_num_args(self.pde) == 2: # pde: f(x, u)
                f = self.pde(inputs, outputs_pde)
            elif get_num_args(self.pde) == 3: # pde: f(x, u, aux), aux can be pde parameters
                if self.auxiliary_var_fn is None:
                    if aux is None or len(aux) == 1:
                        raise ValueError("Auxiliary variable function not defined.")
                    f = self.pde(inputs, outputs_pde, unknowns=aux[1])
                else:
                    f = self.pde(inputs, outputs_pde, model.net.auxiliary_vars)
            if not isinstance(f, (list, tuple)):
                f = [f]

        # build a list of loss_fns
        if not isinstance(loss_fn, (list, tuple)):
            loss_fn = [loss_fn] * (len(f) + len(self.bcs))
        elif len(loss_fn) != len(f) + len(self.bcs):
            raise ValueError(
                "There are {} errors, but only {} losses.".format(
                    len(f) + len(self.bcs), len(loss_fn)
                )
            )

        bcs_start = np.cumsum([0] + self.num_bcs) # num_bcs indicates total number of  BC and IC points
        bcs_start = list(map(int, bcs_start)) # index of bc points in train_x, there can be more than 1 bc, so it is a list

        # summary of unsupervised loss
        # bcs_start[-1] is the number of bcs, so bcs_start[-1]: is the pde loss, f is pde loss list, usually 1-4
        error_f = [fi[bcs_start[-1] :] for fi in f]
        losses = [
            loss_fn[i](bkd.zeros_like(error), error) for i, error in enumerate(error_f)
        ]
        # summary of supervised loss
        for i, bc in enumerate(self.bcs):
            beg, end = bcs_start[i], bcs_start[i + 1]
            # The same BC points are used for training and testing.
            error = bc.error(self.train_x, inputs, outputs, beg, end)
            losses.append(loss_fn[len(error_f) + i](bkd.zeros_like(error), error))

        # losses: List, to be multiplied by weights

        return losses


    @run_if_all_none("train_x", "train_y", "train_aux_vars")
    def train_next_batch(self, batch_size=None): # batch_size not used
        self.train_x_all = self.train_points()
        self.bc_points()  # Generate self.num_bcs and self.train_x_bc
        self.train_x = self.train_x_bc
        if self.pde is not None:
            self.train_x = np.vstack((self.train_x, self.train_x_all))
        self.train_y = self.soln(self.train_x) if self.soln else None
        if self.auxiliary_var_fn is not None:
            self.train_aux_vars = self.auxiliary_var_fn(self.train_x).astype(
                config.real(np)
            )
        return self.train_x, self.train_y, self.train_aux_vars

    @run_if_all_none("test_x", "test_y", "test_aux_vars")
    def test(self):
        if self.num_test is None:
            self.test_x = self.train_x
        else:
            self.test_x = self.test_points()
        self.test_y = self.soln(self.test_x) if self.soln else None
        if self.auxiliary_var_fn is not None:
            self.test_aux_vars = self.auxiliary_var_fn(self.test_x).astype(
                config.real(np)
            )
        return self.test_x, self.test_y, self.test_aux_vars

    def resample_train_points(self, pde_points=True, bc_points=True):
        """Resample the training points for PDE and/or BC."""
        if pde_points:
            self.train_x_all = None
        if bc_points:
            self.train_x_bc = None
        self.train_x, self.train_y, self.train_aux_vars = None, None, None
        self.train_next_batch()

        self.test_x, self.test_y, self.test_aux_vars = None, None, None
        self.test()

    def add_anchors(self, anchors):
        """Add new points for training PDE losses. The BC points will not be updated."""
        anchors = anchors.astype(config.real(np))
        if self.anchors is None:
            self.anchors = anchors
        else:
            self.anchors = np.vstack((anchors, self.anchors))
        self.train_x_all = np.vstack((anchors, self.train_x_all))
        self.train_x = self.bc_points()
        if self.pde is not None:
            self.train_x = np.vstack((self.train_x, self.train_x_all))
        self.train_y = self.soln(self.train_x) if self.soln else None
        if self.auxiliary_var_fn is not None:
            self.train_aux_vars = self.auxiliary_var_fn(self.train_x).astype(
                config.real(np)
            )

    def replace_with_anchors(self, anchors):
        """Replace the current PDE training points with anchors. The BC points will not be changed."""
        self.anchors = anchors.astype(config.real(np))
        self.train_x_all = self.anchors
        self.train_x = self.bc_points()
        if self.pde is not None:
            self.train_x = np.vstack((self.train_x, self.train_x_all))
        self.train_y = self.soln(self.train_x) if self.soln else None
        if self.auxiliary_var_fn is not None:
            self.train_aux_vars = self.auxiliary_var_fn(self.train_x).astype(
                config.real(np)
            )

    # unsupervised points
    @run_if_all_none("train_x_all")
    def train_points(self):
        X = np.empty((0, self.geom.dim), dtype=config.real(np))
        if self.num_domain > 0:
            if self.train_distribution == "uniform":
                X = self.geom.uniform_points(self.num_domain, boundary=False)
            else:
                X = self.geom.random_points(
                    self.num_domain, random=self.train_distribution
                )
        if self.num_boundary > 0:
            if self.train_distribution == "uniform":
                tmp = self.geom.uniform_boundary_points(self.num_boundary)
            else:
                tmp = self.geom.random_boundary_points(
                    self.num_boundary, random=self.train_distribution
                )
            X = np.vstack((tmp, X)).astype(config.real(np)) #  bc points + col points
        if self.anchors is not None:
            X = np.vstack((self.anchors, X))
        if self.exclusions is not None:

            def is_not_excluded(x):
                return not np.any([np.allclose(x, y) for y in self.exclusions])

            X = np.array(list(filter(is_not_excluded, X)))

        X = X.astype(config.real(np))
        self.train_x_all = X
        return X

    # supervised points
    @run_if_all_none("train_x_bc")
    def bc_points(self):
        x_bcs = [bc.collocation_points(self.train_x_all) for bc in self.bcs] # get different bc points from col points
        self.num_bcs = list(map(len, x_bcs))
        self.train_x_bc = (
            np.vstack(x_bcs)
            if x_bcs
            else np.empty([0, self.train_x_all.shape[-1]], dtype=config.real(np))
        )
        return self.train_x_bc

    # test points(uniformly distributed)
    def test_points(self):
        x = self.geom.uniform_points(self.num_test, boundary=False)
        x = np.vstack((self.train_x_bc, x))
        return x


class ParamPDE(PDE):
    def __init__(
        self,
        geometry,
        paramdomain, # additional property, separate from geometry
        param_pde,
        bcs,
        num_domain=0,
        num_boundary=0,
        num_test=None,
        num_params=None, # additional property
        train_distribution="Hammersley",
        anchors=None,
        exclusions=None,
        solution=None,
        auxiliary_var_function=None,
        x_params_fixed=None,  # anchors for parameters
        param_select_strategy="fixed",  # "uniform", "fixed", "fixed_random", "active", "active_replay"
        max_replay_num_params = None
    ):
        self.max_replay_num_params = max_replay_num_params
        self.geom = geometry
        self.pde = param_pde
        self.bcs = bcs if isinstance(bcs, (list, tuple)) else [bcs]

        self.num_domain = num_domain
        self.num_boundary = num_boundary
        self.train_distribution = train_distribution

        self.anchors = None if anchors is None else anchors.astype(config.real(np))
        self.exclusions = exclusions

        self.soln = solution
        self.num_test = num_test

        self.auxiliary_var_fn = auxiliary_var_function

        self.train_x_all = None
        self.train_x_bc = None
        self.num_bcs = []
        self.num_bcs_single = [] # added

        self.train_x, self.train_y = None, None
        self.test_x, self.test_y = None, None
        self.train_aux_vars, self.test_aux_vars = None, None


        # added
        self.paramdomain = paramdomain

        self.param_select_strategy = param_select_strategy  # strategy to select parameter points
        self.num_params = num_params  # maximum number of parameters
        self.x_params_fixed = None if x_params_fixed is None else x_params_fixed.astype(config.real(np))  # fixed parameter points

        self.x_params = None
        self.x_param_loss_dict = {}  # loss for x_params
        self.x_param_coords_dict = {}  # coordinates points for each parameter point
        self.x_param_bcs_dict = {}  # boundary condition points for each parameter point
        self.x_param_loss_weight_dict = {}

        self.x_coords_loss_weight = None
        self.x_bcs_loss_weight = None
        self.x_all_loss_weight = None

        self.x_param_replay = set()  # replayed parameter points
        self.active_search_result = None
        self.loss_transform = False
        if self.param_select_strategy in ["active_cl", "active_cl_replay"]:
            grid_points = self.paramdomain.grid_points.astype(config.real(np))
            self.kdtree = kdtree.KDTree(grid_points)
        else:
            self.kdtree = None

        if self.num_domain > 0:
            num_domain_init = self.num_domain
            self.num_domain = int(self.num_domain / 10)
            self.x_corrds_sparse = self.train_points()
            self.num_domain = num_domain_init
            if self.num_boundary > 0:
                num_boundary_init = self.num_boundary
                self.num_boundary = int(self.num_boundary / 10)
                self.x_bc_sparse = self.bc_points()
                self.num_boundary = num_boundary_init
        self.train_x_all = None
        self.train_x_bc = None

        if self.num_domain > 0:
            self.x_corrds = self.train_points()
            if self.num_boundary > 0:
                self.x_bc = self.bc_points()
                self.num_bcs_single = list(map(len, self.x_bc)) # todo

        self.train_next_batch()
        self.test()

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None, add_weight=False):

        outputs_pde = outputs
        f = [] # pde loss
        if self.pde is not None:
            if get_num_args(self.pde) == 2: # pde: f(x, u)
                f = self.pde(inputs, outputs_pde)
            elif get_num_args(self.pde) == 3: # pde: f(x, u, aux), aux can be pde parameters
                if self.auxiliary_var_fn is None:
                    if aux is None or len(aux) == 1:
                        raise ValueError("Auxiliary variable function not defined.")
                    f = self.pde(inputs, outputs_pde, unknowns=aux[1])
                else:
                    f = self.pde(inputs, outputs_pde, model.net.auxiliary_vars)
            if not isinstance(f, (list, tuple)):
                f = [f]

        # build a list of loss_fns
        if not isinstance(loss_fn, (list, tuple)):
            loss_fn = [loss_fn] * (len(f) + len(self.bcs))
        elif len(loss_fn) != len(f) + len(self.bcs):
            raise ValueError(
                "There are {} errors, but only {} losses.".format(
                    len(f) + len(self.bcs), len(loss_fn)
                )
            )

        bcs_start = np.cumsum([0] + self.num_bcs) # num_bcs indicates total number of  BC and IC points
        bcs_start = list(map(int, bcs_start)) # index of bc points in train_x, there can be more than 1 bc, so it is a list

        # summary of unsupervised loss
        # bcs_start[-1] is the number of bcs, so bcs_start[-1]: is the pde loss, f is pde loss list, usually 1-4

        if add_weight and self.bcs is not None and len(self.bcs) > 0:
            error_f_weight = self.x_all_loss_weight[bcs_start[-1]:]
            error_f = [fi[bcs_start[-1]:] for fi in f]
            losses = [
                loss_fn[i](bkd.zeros_like(error), error, weight=torch.as_tensor(error_f_weight)) for i, error in enumerate(error_f)
            ]
        else:
            error_f = [fi[bcs_start[-1] :] for fi in f]
            losses = [
                loss_fn[i](bkd.zeros_like(error), error) for i, error in enumerate(error_f)
            ]
        # summary of supervised loss
        for i, bc in enumerate(self.bcs):
            beg, end = bcs_start[i], bcs_start[i + 1]

            error = bc.error(self.train_x, inputs, outputs, beg, end)

            if add_weight and not config.use_pde_loss:
                bc_weight = self.x_all_loss_weight[beg:end]
                losses.append(loss_fn[len(error_f) + i](bkd.zeros_like(error), error, weight=torch.as_tensor(bc_weight)))
            else:
                losses.append(loss_fn[len(error_f) + i](bkd.zeros_like(error), error))

        # losses: List, to be multiplied by weights

        return losses

    def losses_train(self, targets, outputs, loss_fn, inputs, model, aux=None):
        """Return a list of losses for training dataset, i.e., constraints."""
        return self.losses(targets, outputs, loss_fn, inputs, model, aux=aux, add_weight=True)

    def losses_test(self, targets, outputs, loss_fn, inputs, model, aux=None):
        """Return a list of losses for test dataset, i.e., constraints."""
        return self.losses(targets, outputs, loss_fn, inputs, model, aux=aux, add_weight=False)

    def combine_corrds_with_params(self, x, x_params):
        x_corrds_with_params = np.empty((0, x.shape[1] + x_params.shape[1]), dtype=config.real(np))
        num_x_corrds = x.shape[0]
        num_x_params = x_params.shape[0]
        for i in range(num_x_params):
            x_corrds_with_param = np.hstack((x, np.tile(x_params[i], (num_x_corrds, 1))))
            x_corrds_with_params = np.vstack((x_corrds_with_params, x_corrds_with_param))
        return x_corrds_with_params

    # sum up x_param_coords_dict
    # key: tuple, like (0.1) or (0.1, 0.01)
    def sum_x_param_coords(self, x_param_coords_dict):

        x_coords_loss_weight_list = []
        x_corrds_with_params_list = []
        for x_param, x_coords in x_param_coords_dict.items():
            x_param_np = tuple2np(x_param)
            x_param_np = x_param_np[np.newaxis, :].astype(config.real(np))
            x_corrds_with_param = np.hstack((x_coords, np.tile(x_param_np, (x_coords.shape[0], 1))))
            x_corrds_with_params_list.append(x_corrds_with_param)
            if x_param in self.x_param_loss_weight_dict:
                x_param_loss_weight = np.ones((x_coords.shape[0],1), dtype=config.real(np)) * self.x_param_loss_weight_dict[x_param]
                x_param_loss_weight = x_param_loss_weight.astype(config.real(np))
            else:
                x_param_loss_weight = np.ones((x_coords.shape[0], 1), dtype=config.real(np))
            x_coords_loss_weight_list.append(x_param_loss_weight)

        x_corrds_with_params = np.vstack(x_corrds_with_params_list)

        self.x_coords_loss_weight = np.vstack(x_coords_loss_weight_list)

        return x_corrds_with_params

    def sum_x_param_bcs(self, x_param_bcs_dict): # todo

        bcs_count = len(self.bcs)
        num_bcs = [0 for i in range(bcs_count)]

        x_corrds_bcs = [[] for i in range(bcs_count)]
        # x_bcs: list[numpy.array]
        x_loss_weight_bcs = [[] for i in range(bcs_count)]

        # 大循环：x_param
        for x_param, x_bcs in x_param_bcs_dict.items():
            x_param_np = tuple2np(x_param)
            x_param_np = x_param_np[np.newaxis, :].astype(config.real(np))

            # 小循环: 不同bc
            for i in range(bcs_count):
                x_bcs_with_param = np.hstack((x_bcs[i], np.tile(x_param_np, (x_bcs[i].shape[0], 1))))
                x_corrds_bcs[i].append(x_bcs_with_param)
                num_bcs[i] += x_bcs[i].shape[0]
                if x_param in self.x_param_loss_weight_dict:
                    x_param_loss_weight = np.ones((x_bcs[i].shape[0], 1), dtype=config.real(np)) * self.x_param_loss_weight_dict[x_param]
                    x_param_loss_weight = x_param_loss_weight.astype(config.real(np))
                else:
                    x_param_loss_weight = np.ones((x_bcs[i].shape[0], 1), dtype=config.real(np))
                x_loss_weight_bcs[i].append(x_param_loss_weight)

        x_corrds_sum_up_bcs = [[] for i in range(bcs_count)]
        for i in range(bcs_count):
            x_corrds_sum_up_bcs[i] = np.vstack(x_corrds_bcs[i])

        x_loss_weight_sum_up_bcs = [[] for i in range(bcs_count)]
        for i in range(bcs_count):
            x_loss_weight_sum_up_bcs[i] = np.vstack(x_loss_weight_bcs[i])

        # train_x_bcs: [[param1 bc1] [param2 bc1]... [param1 bc2] [param2 bc2]...]
        train_x_bcs = np.vstack(x_corrds_sum_up_bcs)

        self.x_bcs_loss_weight = np.vstack(x_loss_weight_sum_up_bcs)

        return train_x_bcs, num_bcs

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

        exp_coeff = config.exp_coeff # 越大，对loss大的施加越大的weight
        exp_coeff_dynamic = config.exp_coeff_dynamic # 越大，对loss下降速率越敏感
        losses[:, 2] = losses[:, 0] / np.sum(losses[:, 0])  # 归一化的loss

        if config.loss_weight_func is not None:
            loss_weight = config.loss_weight_func(self.x_params)
        else:
            loss_weight = np.ones((losses.shape[0], 1), dtype=config.real(np))

        if len(loss_history) > 1: # there is history loss
            loss_weight = loss_weight * np.exp(
                exp_coeff_dynamic * (losses[:, 1] - losses[:, 0]) / (losses[:, 1] + losses[:, 0])) * np.exp(exp_coeff * losses[:, 2])
        else:
            loss_weight = loss_weight * np.exp(exp_coeff * losses[:, 2])

        loss_weight = loss_weight / np.sum(loss_weight) * losses.shape[0] # 归一化
        loss_weight_dict = {}
        for i in range(self.x_params.shape[0]):
            x_param = self.x_params[i, :]
            loss_weight_dict[np2tuple(x_param)] = loss_weight[i]

        self.x_param_loss_weight_dict = loss_weight_dict

    @run_if_all_none("train_x", "train_y", "train_aux_vars")
    def train_next_batch(self, batch_size=None):

        self.train_x_all = self.train_points()
        self.bc_points()
        self.loss_transform = False

        if self.param_select_strategy == "uniform":
            self.x_params = self.paramdomain.uniform_grid_points(self.num_params).astype(config.real(np))
            self.x_param_coords_dict = {}
            self.x_param_bcs_dict = {}
            for i in range(self.x_params.shape[0]):
                x_param = self.x_params[i,:]
                self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                if hasattr(self, "x_bc"):
                    self.x_param_bcs_dict[np2tuple(x_param)] = self.x_bc
                self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0

        elif self.param_select_strategy == "fixed":
            self.x_params = self.x_params_fixed
            self.x_param_coords_dict = {}
            self.x_param_bcs_dict = {}
            for i in range(self.x_params.shape[0]):
                x_param = self.x_params[i, :]
                self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                if hasattr(self, "x_bc"):
                    self.x_param_bcs_dict[np2tuple(x_param)] = self.x_bc
                self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0

        elif self.param_select_strategy == "fixed_random":
            random_param_num = self.num_params - self.x_params_fixed.shape[0]
            assert random_param_num > 0
            random_x_params = self.paramdomain.random_grid_points(random_param_num).astype(config.real(np))
            self.x_params = np.vstack((self.x_params_fixed, random_x_params))
            self.x_param_coords_dict = {}
            self.x_param_bcs_dict = {}
            for i in range(self.x_params.shape[0]):
                x_param = self.x_params[i,:]
                self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                if hasattr(self, "x_bc"):
                    self.x_param_bcs_dict[np2tuple(x_param)] = self.x_bc
                self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0

        elif self.param_select_strategy == "active_greedy" or self.param_select_strategy == "active_cl":
            if self.x_params is None: # initialize
                self.x_params = self.paramdomain.get_corner_points().astype(config.real(np))
                self.x_param_coords_dict = {}
                self.x_param_bcs_dict = {}
                for i in range(self.x_params.shape[0]):
                    x_param = self.x_params[i, :]
                    self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                    if hasattr(self, "x_bc"):
                        self.x_param_bcs_dict[np2tuple(x_param)] = self.x_bc
                    self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0
            else:
                print("x_params: ", x_params2str(self.x_params))
                if len(self.x_params) < self.num_params:
                    search_result = self.active_search_result
                    new_x_params = search_result[0][0]
                    if new_x_params is not None:
                        print("new_x_params: ", new_x_params)
                        self.x_param_coords_dict[new_x_params] = self.x_corrds
                        if hasattr(self, "x_bc"):
                            self.x_param_bcs_dict[new_x_params] = self.x_bc
                        self.x_params = np.vstack((self.x_params, tuple2np(new_x_params)))
                else:
                    print("num of x_params reach the limit, no new x_params added.")
                if self.param_select_strategy == "active_cl":
                    self.set_x_param_loss_weight()
                    print_loss_weight(self.x_params, self.x_param_loss_weight_dict, self.x_param_loss_dict)

        elif self.param_select_strategy == "active_greedy_replay" or self.param_select_strategy == "active_cl_replay":
            if self.x_params is None:  # initialize
                self.x_params = self.paramdomain.get_corner_points().astype(config.real(np))
                self.x_param_coords_dict = {}
                self.x_param_bcs_dict = {}
                for i in range(self.x_params.shape[0]):
                    x_param = self.x_params[i, :]
                    self.x_param_coords_dict[np2tuple(x_param)] = self.x_corrds
                    if hasattr(self, "x_bc"):
                        self.x_param_bcs_dict[np2tuple(x_param)] = self.x_bc
                    self.x_param_loss_weight_dict[np2tuple(x_param)] = 1.0
            else:
                if len(self.x_params) < self.num_params:
                    print("x_params: ", x_params2str(self.x_params))
                    search_result = self.active_search_result
                    new_x_params = search_result[0][0]
                    if new_x_params is not None:
                        print("new_x_params: ", new_x_params)
                        self.x_param_coords_dict[new_x_params] = self.x_corrds
                        if hasattr(self, "x_bc"):
                            self.x_param_bcs_dict[new_x_params] = self.x_bc
                        self.x_params = np.vstack((self.x_params, tuple2np(new_x_params)))
                    if len(self.x_params) == self.num_params - 1:
                        self.loss_transform = True

                elif len(self.x_params) < self.max_replay_num_params:  # len(self.x_params) == self.num_params, start to replay
                    print("x_params: ", x_params2str(self.x_params))
                    self.loss_transform = True
                    search_result = self.active_search_result # loss_transform=True
                    # 参数分3种：未加入的，加入的非回放，加入的回放
                    # search result分别为：最大未加入，最大回放，最小未回放
                    assert search_result[0][0] is not None
                    if search_result[0][1] > search_result[2][1] and search_result[0][1] > search_result[1][1]:
                        replayed_x_param = search_result[2][0]
                        new_x_params = search_result[0][0]
                        print("new_x_params: ", new_x_params)
                        print("replayed_x_param: ", replayed_x_param)
                        self.x_params = np.vstack((self.x_params, tuple2np(new_x_params)))
                        self.x_param_coords_dict[new_x_params] = self.x_corrds
                        self.x_param_coords_dict[replayed_x_param] = self.x_corrds_sparse
                        if hasattr(self, "x_bc"):
                            self.x_param_bcs_dict[new_x_params] = self.x_bc
                            self.x_param_bcs_dict[replayed_x_param] = self.x_bc_sparse
                        self.x_param_replay.add(replayed_x_param)
                    elif search_result[2][1] < search_result[1][1]:
                        replayed_x_param = search_result[2][0]
                        new_x_params = search_result[1][0]
                        print("no new param points added, but adjust in x_params")
                        self.x_param_coords_dict[new_x_params] = self.x_corrds
                        self.x_param_coords_dict[replayed_x_param] = self.x_corrds_sparse
                        if hasattr(self, "x_bc"):
                            self.x_param_bcs_dict[new_x_params] = self.x_bc
                            self.x_param_bcs_dict[replayed_x_param] = self.x_bc_sparse
                        self.x_param_replay.add(replayed_x_param)
                        self.x_param_replay.remove(new_x_params)
                    else:
                        print("no better x_params found, no new x_params added.")
                else:
                    print("num of x_params reach the max replay limit, no new x_params added.")
                if self.param_select_strategy == "active_cl_replay":
                    self.set_x_param_loss_weight()
                    print_loss_weight(self.x_params, self.x_param_loss_weight_dict, self.x_param_loss_dict)

        train_x = self.sum_x_param_coords(self.x_param_coords_dict)

        if self.pde is not None and len(self.bcs) > 0:
            train_x_bcs, num_bcs = self.sum_x_param_bcs(self.x_param_bcs_dict)
            train_x = np.vstack((train_x_bcs, train_x)) # bc points at the beginning
            self.num_bcs = num_bcs

        if self.x_coords_loss_weight is not None and self.x_bcs_loss_weight is not None:
            self.x_all_loss_weight = np.vstack((self.x_bcs_loss_weight, self.x_coords_loss_weight))

        self.train_x = train_x
        self.train_y = self.soln(self.train_x) if self.soln else None
        if self.auxiliary_var_fn is not None:
            self.train_aux_vars = self.auxiliary_var_fn(self.train_x).astype(
                config.real(np)
            )

        return self.train_x, self.train_y, self.train_aux_vars

    @run_if_all_none("test_x", "test_y", "test_aux_vars")
    def test(self):
        if self.num_test is None: # param pde can not use num_test, bc begin end indexs are wrong
            self.test_x = self.train_x
        else:
            self.test_x = self.test_points()
            self.test_x = self.combine_corrds_with_params(self.test_x, self.x_params)
        self.test_y = self.soln(self.test_x).astype(config.real(np)) if self.soln else None
        if self.auxiliary_var_fn is not None:
            self.test_aux_vars = self.auxiliary_var_fn(self.test_x).astype(
                config.real(np)
            )
        return self.test_x, self.test_y, self.test_aux_vars

    @run_if_all_none("train_x_bc")
    def bc_points(self):
        self.train_x_bc = [bc.collocation_points(self.train_x_all).astype(config.real(np)) for bc in self.bcs]  # get different bc points from col points

        return self.train_x_bc

    def test_points(self):
        x = self.geom.uniform_points(self.num_test, boundary=False).astype(config.real(np))
        train_x_bc = np.vstack(self.train_x_bc)
        x = np.vstack((train_x_bc, x))
        return x

    def get_param_sample_num_dict(self):
        param_sample_num_dict = {}
        for x_param in self.x_param_coords_dict.keys():
            param_sample_num_dict[x_param] = self.x_param_coords_dict[x_param].shape[0]

        return param_sample_num_dict

class TimePDE(PDE):

    def __init__(
        self,
        geometryxtime,
        pde,
        ic_bcs,
        num_domain=0,
        num_boundary=0,
        num_initial=0,
        train_distribution="Hammersley",
        anchors=None,
        exclusions=None,
        solution=None,
        num_test=None,
        auxiliary_var_function=None,
    ):
        self.num_initial = num_initial
        super().__init__(
            geometryxtime,
            pde,
            ic_bcs,
            num_domain,
            num_boundary,
            train_distribution=train_distribution,
            anchors=anchors,
            exclusions=exclusions,
            solution=solution,
            num_test=num_test,
            auxiliary_var_function=auxiliary_var_function,
        )

    # add IC points to the training points
    @run_if_all_none("train_x_all")
    def train_points(self):
        X = super().train_points()
        if self.num_initial > 0:
            if self.train_distribution == "uniform":
                tmp = self.geom.uniform_initial_points(self.num_initial)
            else:
                tmp = self.geom.random_initial_points(
                    self.num_initial, random=self.train_distribution
                )
            if self.exclusions is not None:

                def is_not_excluded(x):
                    return not np.any([np.allclose(x, y) for y in self.exclusions])

                tmp = np.array(list(filter(is_not_excluded, tmp)))
            X = np.vstack((tmp, X))
        self.train_x_all = X
        return X


class ParamTimePDE(ParamPDE):
    def __init__(
        self,
        geometryxtime,
        paramdomain,
        param_pde,
        ic_bcs,
        num_domain=0,
        num_boundary=0,
        num_initial=0, # additional input for time dependent PDE
        num_test=None,
        num_params=0,
        train_distribution="Hammersley",
        anchors=None,
        exclusions=None,
        solution=None,
        auxiliary_var_function=None,
        x_params_fixed=None,
        param_select_strategy="uniform",
        max_replay_num_params=None
    ):
        self.num_initial = num_initial


        super(ParamTimePDE, self).__init__(
            geometryxtime,
            paramdomain,
            param_pde,
            ic_bcs,
            num_domain,
            num_boundary,
            num_test=num_test,
            num_params=num_params,
            train_distribution=train_distribution,
            anchors=anchors,
            exclusions=exclusions,
            solution=solution,
            auxiliary_var_function=auxiliary_var_function,
            x_params_fixed=x_params_fixed,
            param_select_strategy=param_select_strategy,
            max_replay_num_params=max_replay_num_params
        )

    @run_if_all_none("train_x_all")
    def train_points(self):
        X = super().train_points()
        if self.num_initial > 0:
            if self.train_distribution == "uniform":
                tmp = self.geom.uniform_initial_points(self.num_initial)
            else:
                tmp = self.geom.random_initial_points(
                    self.num_initial, random=self.train_distribution
                )
            if self.exclusions is not None:
                def is_not_excluded(x):
                    return not np.any([np.allclose(x, y) for y in self.exclusions])

                tmp = np.array(list(filter(is_not_excluded, tmp)))
            X = np.vstack((tmp, X))
        self.train_x_all = X
        return X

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
    try:
        for i in range(x_params.shape[0]):
            loss_weight[i] = x_param_loss_weight_dict[np2tuple(x_params[i,:])]
        print("loss_weight: ", loss_weight)

        loss = np.zeros((x_params.shape[0],))
        for i in range(x_params.shape[0]):
            loss_list = x_param_loss_dict[np2tuple(x_params[i,:])]
            loss[i] = loss_list[-1]
        print("loss: ", loss)
    except Exception as e:
        print(e)
        pass