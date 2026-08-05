__all__ = ["ParamLossHistory", "ParamModel", "ParamTrainState"]

import pickle
import time
import numpy as np
import timeit
import datetime
from . import config
from . import display
from . import gradients as grad
from . import losses as losses_module
from . import metrics as metrics_module
from . import optimizers
from . import utils
from .backend import backend_name, torch
from .callbacks import CallbackList
# from sklearn.gaussian_process import GaussianProcessRegressor
# from sklearn.gaussian_process.kernels import Matern
# import bayes_opt
# from scipy.optimize import minimize
from .data.pde import print_loss_weight


def _import_bayesian_optimization():
    try:
        from bayes_opt import BayesianOptimization, UtilityFunction
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Bayesian active search requires the 'bayesian-optimization' package. "
            "Install it before running active_cl methods."
        ) from exc
    return BayesianOptimization, UtilityFunction

class ParamModel:
    def __init__(self, data, net):

        self.net = net
        self.opt_name = None
        self.train_state = ParamTrainState()
        self.losshistory = ParamLossHistory()
        self.active_search_record = ActiveSearchRecord()
        self.opt = None
        self.metrics_list = None


        self.data = data
        self.batch_size = None
        self.callbacks = None
        self.metrics = None
        self.external_trainable_variables = []
        self.stop_training = False

        self.outputs = None
        self.outputs_losses_train = None
        self.outputs_losses_test = None
        self.train_step = None
        self.lr_scheduler = None

        self.time_cost = None

        cuda_available = torch.cuda.is_available()
        print("Is cuda available:", cuda_available)
        if cuda_available:
            device_properties = torch.cuda.get_device_properties(0)
            print("Device name:", device_properties.name)
        else:
            print("Device name: CPU")

    @utils.timing
    def compile(
        self,
        optimizer,
        lr=None,
        loss="MSE",
        metrics=None,
        decay=None,
        loss_weights=None,
        external_trainable_variables=None,
        regularize_param=None,
    ):
        self.regularize_param = regularize_param

        print("Compiling model...")

        self.opt_name = optimizer
        loss_fn = losses_module.get(loss)
        self.losshistory.set_loss_weights(loss_weights)
        if external_trainable_variables is None:
            self.external_trainable_variables = []
        else:
            if not isinstance(external_trainable_variables, list):
                external_trainable_variables = [external_trainable_variables]
            self.external_trainable_variables = external_trainable_variables

        self._compile_pytorch(lr, loss_fn, decay, loss_weights)

        if metrics:
            self.metrics_list = metrics
        elif self.metrics_list is None:
            self.metrics_list = []

        display.training_display = display.TrainingDisplay(metric_names=self.metrics_list)

        self.metrics = [metrics_module.get(m) for m in self.metrics_list]

    def _compile_pytorch(self, lr, loss_fn, decay, loss_weights):

        # output but do not calculate losses
        def outputs(training, inputs):
            self.net.train(mode=training)
            with torch.no_grad():
                if isinstance(inputs, tuple):
                    inputs = tuple(
                        map(lambda x: torch.as_tensor(x).requires_grad_(), inputs)
                    )
                else:
                    inputs = torch.as_tensor(inputs)
                    inputs.requires_grad_()

            grad.clear()
            return self.net(inputs)

        # output and calculate losses (weighted)
        def outputs_losses(training, inputs, targets, auxiliary_vars, losses_fn):

            self.net.auxiliary_vars = None

            # set auxiliary_vars to net
            if auxiliary_vars is not None:
                self.net.auxiliary_vars = torch.as_tensor(auxiliary_vars)
            self.net.train(mode=training)
            if isinstance(inputs, tuple):
                inputs = tuple(
                    map(lambda x: torch.as_tensor(x).requires_grad_(), inputs)
                )
            else:
                inputs = torch.as_tensor(inputs)
                inputs.requires_grad_()
            outputs_ = self.net(inputs)

            # Data losses
            if targets is not None:
                targets = torch.as_tensor(targets)
            losses = losses_fn(targets, outputs_, loss_fn, inputs, self)
            if not isinstance(losses, list):
                losses = [losses]
            losses = torch.stack(losses)
            # Weighted losses
            if loss_weights is not None:
                losses *= torch.as_tensor(loss_weights)
            # Clear cached Jacobians and Hessians.
            grad.clear()
            return outputs_, losses

        # outputs_losses, turn on and off training mode
        def outputs_losses_train(inputs, targets, auxiliary_vars):
            return outputs_losses(
                True, inputs, targets, auxiliary_vars, self.data.losses_train
            )

        def outputs_losses_test(inputs, targets, auxiliary_vars):
            return outputs_losses(
                False, inputs, targets, auxiliary_vars, self.data.losses_test
            )

        # Another way is using per-parameter options
        # https://pytorch.org/docs/stable/optim.html#per-parameter-options,
        # but not all optimizers (such as L-BFGS) support this.
        if self.regularize_param:
            regularized_variables, not_regularized_variables = self.net.get_regularized_parameters()
            if self.opt_name == "adam":
                self.opt = torch.optim.Adam(
                    [{"params":regularized_variables,'weight_decay': self.regularize_param},
                     {"params":not_regularized_variables}],
                    lr=lr
                )
            elif self.opt_name in ["L-BFGS", "L-BFGS-B"]:
                from deepxde.optimizers.config import LBFGS_options
                self.opt = torch.optim.LBFGS(
                    not_regularized_variables,
                    lr=1,
                    max_iter=LBFGS_options["iter_per_step"],
                    max_eval=LBFGS_options["fun_per_step"],
                    tolerance_grad=LBFGS_options["gtol"],
                    tolerance_change=LBFGS_options["ftol"],
                    history_size=LBFGS_options["maxcor"],
                    line_search_fn=None,
                )
            else:
                raise ValueError("Regularization is not supported for this optimizer")
            if decay is not None:
                self.lr_scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=decay[1], gamma=decay[2])
            else:
                self.lr_scheduler = None

        else:
            trainable_variables = (
                list(self.net.parameters()) + self.external_trainable_variables
            )
            if self.net.regularizer is None:
                self.opt, self.lr_scheduler = optimizers.get(
                    trainable_variables, self.opt_name, learning_rate=lr, decay=decay
                )
            else:
                if self.net.regularizer[0] == "l2":
                    self.opt, self.lr_scheduler = optimizers.get(
                        trainable_variables,
                        self.opt_name,
                        learning_rate=lr,
                        decay=decay,
                        weight_decay=self.net.regularizer[1],
                    )
                else:
                    raise NotImplementedError(
                        f"{self.net.regularizer[0]} regularization to be implemented for "
                        "backend pytorch."
                    )

        def train_step(inputs, targets, auxiliary_vars):
            def closure():
                losses = outputs_losses_train(inputs, targets, auxiliary_vars)[1]
                total_loss = torch.sum(losses)
                self.opt.zero_grad()
                total_loss.backward()
                return total_loss

            self.opt.step(closure)

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        # Callables
        self.outputs = outputs
        self.outputs_losses_train = outputs_losses_train
        self.outputs_losses_test = outputs_losses_test
        self.train_step = train_step

    # outputs without calculating losses, convert to numpy
    def _outputs(self, training, inputs):
        outs = self.outputs(training, inputs)
        return utils.to_numpy(outs)


    # output losse, convert to numpy
    def _outputs_losses(self, training, inputs, targets, auxiliary_vars):
        if training:
            outputs_losses = self.outputs_losses_train
        else:
            outputs_losses = self.outputs_losses_test

        # turn off gradient !!
        self.net.requires_grad_(requires_grad=False)
        outs = outputs_losses(inputs, targets, auxiliary_vars)
        self.net.requires_grad_()

        return utils.to_numpy(outs[0]), utils.to_numpy(outs[1])

    # train step: calculate loss, backprop, update weights
    def _train_step(self, inputs, targets, auxiliary_vars):
        self.train_step(inputs, targets, auxiliary_vars)

    @utils.timing
    def train(
        self,
        iterations=None,
        batch_size=None,
        display_every=1000,
        disregard_previous_best=False,
        callbacks=None,
        model_restore_path=None,
        model_save_path=None,
        epochs=None,
        resample_every=None # resample and change train data
    ):
        if iterations is None and epochs is not None:
            print(
                "Warning: epochs is deprecated and will be removed in a future version."
                " Use iterations instead."
            )
            iterations = epochs
        self.batch_size = batch_size
        self.callbacks = CallbackList(callbacks=callbacks)
        self.callbacks.set_model(self)
        if disregard_previous_best:
            self.train_state.disregard_best()

        if model_restore_path is not None:
            self.restore(model_restore_path, verbose=1)


        print("Training model...\n")

        self.stop_training = False

        # initial train data and test data
        self.train_state.set_data_train(*self.data.train_next_batch(self.batch_size)) # ???
        self.train_state.set_data_test(*self.data.test())
        self._test()

        # start training
        self.callbacks.on_train_begin()
        ts = timeit.default_timer()

        # choose optimizer: lbfgs or sgd
        if optimizers.is_external_optimizer(self.opt_name):
            if iterations:
                optimizers.set_LBFGS_options(maxiter=iterations)
            if iterations > 0:
                self._train_pytorch_lbfgs()
        else:
            if iterations is None:
                raise ValueError("No iterations for {}.".format(self.opt_name))
            if iterations > 0:
                self._train_sgd(iterations, display_every, resample_every=resample_every)

        self.callbacks.on_train_end()
        te = timeit.default_timer()
        self.time_cost = int(te - ts)

        # display and save
        display.training_display.summary(self.train_state)
        if model_save_path is not None:
            self.save(model_save_path, verbose=1)
        return self.losshistory, self.train_state

    def get_time_cost(self):
        return self.time_cost

    def get_param_residue(self, param): # param: 1d tuple
        x_corrds = self.data.x_corrds
        if hasattr(self.data, 'x_bc') and len(self.data.bcs) > 0:
            num_bcs = self.data.num_bcs
            x_bc = self.data.x_bc
            x_corrds = np.vstack(x_bc + [x_corrds])
            self.data.num_bcs = self.data.num_bcs_single

        param2d = tuple2np(param)[np.newaxis, :].astype(config.real(np))
        x_corrds_with_params = self.data.combine_corrds_with_params(x_corrds, param2d)
        target = self.data.soln(x_corrds_with_params) if self.data.soln else None

        if config.use_pde_loss:
            f = self.predict(x_corrds_with_params,operator=self.data.pde)
            total_loss = np.mean(np.absolute(f)).astype(float)
        else:
            losses = self._outputs_losses(False, x_corrds_with_params, target, self.train_state.train_aux_vars)[1]
            total_loss = np.sum(losses).astype(float)

        if hasattr(self.data, 'x_bc') and len(self.data.bcs) > 0:
            self.data.num_bcs = num_bcs

        return total_loss


    # param: 1d np array
    # params: 2d np array
    def set_loss_dict_greedy(self):
        greedy_ts = time.time()
        max_loss_in_x_param_replay = 0
        min_loss_in_x_param_not_replay = 1e10
        max_loss_not_in_x_param = 0

        max_loss_param_in_x_param_replay = None
        min_loss_param_in_x_param_not_replay = None
        max_loss_param_not_in_x_param = None

        corner_points_list = self.data.paramdomain.get_corner_points().tolist()
        grid_points = self.data.paramdomain.grid_points.astype(config.real(np))
        new_x_param_loss_dict = {}

        for i in range(grid_points.shape[0]):
            param = grid_points[i,:]
            param_tuple = np2tuple(param)
            loss = self.get_param_residue(param_tuple)
            if param_tuple in self.data.x_param_coords_dict:
                if param_tuple in self.data.x_param_loss_dict:
                    old_loss = self.data.x_param_loss_dict[param_tuple]
                    new_loss = old_loss + [loss]
                    new_x_param_loss_dict[param_tuple] = new_loss
                else:
                    new_x_param_loss_dict[param_tuple] = [loss]

            # loss transform
            if self.data.loss_transform and config.active_search_func is not None:
                loss_transformed = config.active_search_func(loss, param)
                loss = loss_transformed

            if param_tuple in self.data.x_param_coords_dict:
                if loss > max_loss_in_x_param_replay and param_tuple in self.data.x_param_replay:
                    max_loss_in_x_param_replay = loss
                    max_loss_param_in_x_param_replay = param_tuple

                if loss < min_loss_in_x_param_not_replay and param_tuple in self.data.x_param_coords_dict and param_tuple not in self.data.x_param_replay:
                    if param.tolist() not in corner_points_list:
                        min_loss_in_x_param_not_replay = loss
                        min_loss_param_in_x_param_not_replay = param_tuple
            else:
                if loss > max_loss_not_in_x_param:
                    max_loss_not_in_x_param = loss
                    max_loss_param_not_in_x_param = param_tuple

        active_search_result = [[max_loss_param_not_in_x_param, max_loss_not_in_x_param],
            [max_loss_param_in_x_param_replay, max_loss_in_x_param_replay],
            [min_loss_param_in_x_param_not_replay, min_loss_in_x_param_not_replay]]

        new_x_param_loss_dict[max_loss_param_not_in_x_param] = [self.get_param_residue(max_loss_param_not_in_x_param)]

        greedy_te = time.time()
        print("greedy time elapsed: " + str(greedy_te - greedy_ts))
        return new_x_param_loss_dict, active_search_result

    # https://blog.csdn.net/m0_59596937/article/details/134937901
    def set_loss_dict_bayesian(self):
        BayesianOptimization, UtilityFunction = _import_bayesian_optimization()

        space_tranform = config.search_space_tranform
        space_inverse_tranform = config.search_space_inverse_tranform

        bayesian_ts = time.time()
        max_loss_in_x_param_replay = 0
        min_loss_in_x_param_not_replay = 1e10
        max_loss_not_in_x_param = 0

        max_loss_param_in_x_param_replay = None
        min_loss_param_in_x_param_not_replay = None
        max_loss_param_not_in_x_param = None

        corner_points_list = self.data.paramdomain.get_corner_points().tolist()
        grid_points = self.data.paramdomain.grid_points.astype(config.real(np))
        grid_points_trans = space_tranform(grid_points)
        new_x_param_loss_dict = {}

        register_x = self.data.x_params
        register_x_trans = space_tranform(register_x) # transform
        register_y = np.zeros(register_x.shape[0])
        for i in range(register_x.shape[0]):
            param = register_x[i, :]
            param_tuple = np2tuple(param)
            loss = self.get_param_residue(param_tuple)
            if param_tuple in self.data.x_param_coords_dict:
                if param_tuple in self.data.x_param_loss_dict:
                    old_loss = self.data.x_param_loss_dict[param_tuple]
                    new_loss = old_loss + [loss]
                    new_x_param_loss_dict[param_tuple] = new_loss
                else:
                    new_x_param_loss_dict[param_tuple] = [loss]

            if self.data.loss_transform and config.active_search_func is not None:
                loss_transformed = config.active_search_func(loss, param)
                loss = loss_transformed

            register_y[i] = loss

            if loss > max_loss_in_x_param_replay and param_tuple in self.data.x_param_replay:
                max_loss_in_x_param_replay = loss
                max_loss_param_in_x_param_replay = param_tuple

            if loss < min_loss_in_x_param_not_replay and param_tuple in self.data.x_param_coords_dict and param_tuple not in self.data.x_param_replay:
                if param.tolist() not in corner_points_list:
                    min_loss_in_x_param_not_replay = loss
                    min_loss_param_in_x_param_not_replay = param_tuple

        # bayesian optimization
        param_dim = grid_points.shape[1]
        bounds = {}

        variable_names = []
        for i in range(param_dim):
            variable_names.append('x' + str(i))
            bounds['x' + str(i)] = (grid_points_trans[:, i].min(), grid_points_trans[:, i].max()) # transform

        if self.data.loss_transform and config.active_search_func is not None:
            def func(x0=None, x1=None, x2=None, x3=None):
                param = np.zeros(param_dim)
                for i in range(param_dim):
                    param[i] = eval('x' + str(i))
                loss = self.get_param_residue(np2tuple(space_inverse_tranform(param))) # inverse transform
                loss_transformed = config.active_search_func(loss, np2tuple(space_inverse_tranform(param))) # inverse transform
                return loss_transformed
        else:
            def func(x0=None, x1=None, x2=None, x3=None):
                param = np.zeros(param_dim)
                for i in range(param_dim):
                    param[i] = eval('x' + str(i))
                return self.get_param_residue(np2tuple(space_inverse_tranform(param))) # inverse transform

        optimizer = BayesianOptimization(
            f=func,
            pbounds=bounds,
            allow_duplicate_points=True
        )

        if config.bayesian_length_scale is not None:
            optimizer._gp.kernel.set_params(length_scale=config.bayesian_length_scale)
        if config.bayesian_kappa is not None:
            kappa = config.bayesian_kappa
        else:
            kappa = 2.576
        utility = UtilityFunction(kind="ucb", kappa=kappa)
        if config.bayesian_n_iter is not None:
            n_iter = config.bayesian_n_iter
        else:
            n_iter = 10

        for i in range(register_x_trans.shape[0]):
            register_point = {}
            for j in range(param_dim):
                register_point[variable_names[j]] = register_x_trans[i, j].astype(float) # tranform
            optimizer.register(params=register_point, target=register_y[i])

        optimizer.maximize(init_points=0, n_iter=n_iter, acquisition_function=utility)

        if not config.fit_all:
            max_result = optimizer.max
            max_param = np.zeros(param_dim)
            for i in range(param_dim):
                max_param[i] = eval('max_result[\'params\'][\'x' + str(i) + '\']')
            max_param = space_inverse_tranform(max_param) # inverse transform
            max_loss = eval('max_result[\'target\']')

            # find the nearest grid point
            query_times = len(self.data.x_params)
            dist, idx = self.data.kdtree.query(max_param, k=query_times)
            for i in range(query_times):
                point = np2tuple(grid_points[idx[i]])
                if point not in self.data.x_param_coords_dict:
                    max_loss_param_not_in_x_param = point
                    max_loss_not_in_x_param = optimizer._gp.predict(
                        grid_points_trans[idx[i]][np.newaxis, :].astype(config.real(np)), return_std=False)[0]
                    break
        else:
            max_param = None
            max_loss = 0
            for i in range(grid_points.shape[0]):
                param = grid_points[i, :]
                if param.tolist() not in register_x:
                    param_trans = grid_points_trans[i, :]
                    gp_input = param_trans[np.newaxis, :].astype(config.real(np))
                    gp_pred = optimizer._gp.predict(gp_input, return_std=False)
                    new_loss = gp_pred[0]
                    if new_loss > max_loss:
                        max_loss = new_loss
                        max_param = param
            max_loss_param_not_in_x_param = np2tuple(max_param)
            max_loss_not_in_x_param = max_loss

        print("*************** Bayesian search and align *****************")
        print("precise search:" + str(np2tuple(max_param)) + "  loss:" + str(max_loss))
        print("align to grid:" + str(max_loss_param_not_in_x_param) +
              " loss:" + str(max_loss_not_in_x_param))

        new_x_param_loss_dict[max_loss_param_not_in_x_param] = [self.get_param_residue(max_loss_param_not_in_x_param)]
        active_search_result = [[max_loss_param_not_in_x_param, max_loss_not_in_x_param],
                                [max_loss_param_in_x_param_replay, max_loss_in_x_param_replay],
                                [min_loss_param_in_x_param_not_replay, min_loss_in_x_param_not_replay]]

        bayesian_te = time.time()
        print("bayesian time elapsed: " + str(bayesian_te - bayesian_ts))
        return new_x_param_loss_dict, active_search_result


    def _train_sgd(self, iterations, display_every, resample_every=None):
        param_select_strategy = self.data.param_select_strategy
        mode = None
        if param_select_strategy == "active_greedy" or param_select_strategy == "active_greedy_replay":
            mode = 'greedy'
        if param_select_strategy == "active_cl" or param_select_strategy == "active_cl_replay":
            mode = 'bayesian'

        for i in range(iterations):
            self.callbacks.on_epoch_begin()
            self.callbacks.on_batch_begin()

            self.train_state.set_data_train(
                *self.data.train_next_batch(self.batch_size)
            )

            # time1 = time.time()
            self._train_step(
                self.train_state.X_train,
                self.train_state.y_train,
                self.train_state.train_aux_vars,
            )
            # time2 = time.time()
            # print("train time elapsed every epoch: " + str(time2 - time1))

            if resample_every and self.train_state.step % resample_every in {0,1}:
                torch.cuda.empty_cache()

            self.train_state.epoch += 1
            self.train_state.step += 1
            if self.train_state.step % display_every == 0 or i + 1 == iterations:
                self.train_state.set_data_test(*self.data.test())
                self._test()
                # print(torch.cuda.memory_summary())

            if resample_every and self.train_state.step % resample_every == 0:
                if mode:
                    if mode == 'greedy':
                        x_param_loss_dict, active_search_result = self.set_loss_dict_greedy()
                        self.data.x_param_loss_dict = x_param_loss_dict
                        self.data.active_search_result = active_search_result
                    elif mode == 'bayesian':
                        x_param_loss_dict, active_search_result = self.set_loss_dict_bayesian()
                        self.data.x_param_loss_dict = x_param_loss_dict
                        self.data.active_search_result = active_search_result
                        if config.compare_bayesian:
                            _, active_search_result_greedy = self.set_loss_dict_greedy()
                            print(f"Bayesian search:{active_search_result[0]}")
                            print(f"Greedy search:{active_search_result_greedy[0]}")

                    self.data.resample_train_points()

                    # record loss
                    history_loss_dict = self.data.x_param_loss_dict
                    loss_dict = {}
                    for item, loss_list in history_loss_dict.items():
                        loss_dict[item] = loss_list[-1]
                    self.active_search_record.loss_record[self.train_state.step] = loss_dict
                    self.active_search_record.params_record[self.train_state.step] = self.data.x_params.tolist()
                    self.active_search_record.params_sample_num_record[self.train_state.step] = self.data.get_param_sample_num_dict()
                    self.active_search_record.params_loss_weight_record[self.train_state.step] = self.data.x_param_loss_weight_dict

            self.callbacks.on_batch_end()
            self.callbacks.on_epoch_end()

            if self.stop_training:
                break

    def _train_pytorch_lbfgs(self, resample_every=None):
        # reset loss weight
        if self.data.param_select_strategy in ["active_cl", "active_cl_replay"]:
            config.exp_coeff = 0
            config.exp_coeff_dynamic = 0
            self.data.set_x_param_loss_weight()
        prev_n_iter = 0
        while prev_n_iter < optimizers.LBFGS_options["maxiter"]:
            self.callbacks.on_epoch_begin()
            self.callbacks.on_batch_begin()

            self.train_state.set_data_train(
                *self.data.train_next_batch(self.batch_size)
            )
            self._train_step(
                self.train_state.X_train,
                self.train_state.y_train,
                self.train_state.train_aux_vars,
            )

            n_iter = self.opt.state_dict()["state"][0]["n_iter"]
            if prev_n_iter == n_iter:
                # Converged
                break

            self.train_state.epoch += n_iter - prev_n_iter
            self.train_state.step += n_iter - prev_n_iter
            prev_n_iter = n_iter
            self._test()

            self.callbacks.on_batch_end()
            self.callbacks.on_epoch_end()

            if self.stop_training:
                break

    def _test(self):

        (
            self.train_state.y_pred_train,
            self.train_state.loss_train,
        ) = self._outputs_losses(
            False, # change True to False
            self.train_state.X_train,
            self.train_state.y_train,
            self.train_state.train_aux_vars,
        )
        self.train_state.y_pred_test, self.train_state.loss_test = self._outputs_losses(
            False,
            self.train_state.X_test,
            self.train_state.y_test,
            self.train_state.test_aux_vars,
        )

        if isinstance(self.train_state.y_test, (list, tuple)):
            self.train_state.metrics_test = [
                m(self.train_state.y_test[i], self.train_state.y_pred_test[i])
                for m in self.metrics
                for i in range(len(self.train_state.y_test))
            ]
        else:
            self.train_state.metrics_test = [
                m(self.train_state.y_test, self.train_state.y_pred_test)
                for m in self.metrics
            ]

        self.train_state.update_best()
        self.losshistory.append(
            self.train_state.step,
            self.train_state.loss_train,
            self.train_state.loss_test,
            self.train_state.metrics_test,
        )

        if (
            np.isnan(self.train_state.loss_train).any()
            or np.isnan(self.train_state.loss_test).any()
        ):
            self.stop_training = True

        display.training_display(self.train_state)

    def test_param(self, finetune_param):
        self.data.param_select_strategy = "fixed"
        self.data.x_params_fixed = finetune_param.astype(config.real(np))
        self.data.resample_train_points()
        self.train_state.set_data_train(
            *self.data.train_next_batch(self.batch_size)
        )
        self._test()


    def predict(self, x, operator=None, callbacks=None):
        """Generates predictions for the input samples. If `operator` is ``None``,
        returns the network output, otherwise returns the output of the `operator`.

        Args:
            x: The network inputs. A Numpy array or a tuple of Numpy arrays.
            operator: A function takes arguments (`inputs`, `outputs`) or (`inputs`,
                `outputs`, `auxiliary_variables`) and outputs a tensor. `inputs` and
                `outputs` are the network input and output tensors, respectively.
                `auxiliary_variables` is the output of `auxiliary_var_function(x)`
                in `dde.data.PDE`. `operator` is typically chosen as the PDE (used to
                define `dde.data.PDE`) to predict the PDE residual.
            callbacks: List of ``dde.callbacks.Callback`` instances. List of callbacks
                to apply during prediction.
        """
        if isinstance(x, tuple):
            x = tuple(np.asarray(xi, dtype=config.real(np)) for xi in x)
        else:
            x = np.asarray(x, dtype=config.real(np))
        callbacks = CallbackList(callbacks=callbacks)
        callbacks.set_model(self)
        callbacks.on_predict_begin()

        if operator is None:
            y = self._outputs(False, x)
            callbacks.on_predict_end()
            return y

        # operator is not None
        if utils.get_num_args(operator) == 3:
            aux_vars = self.data.auxiliary_var_fn(x).astype(config.real(np))

        self.net.eval()
        inputs = torch.as_tensor(x)
        inputs.requires_grad_()
        outputs = self.net(inputs)
        if utils.get_num_args(operator) == 2:
            y = operator(inputs, outputs)
        elif utils.get_num_args(operator) == 3:
            # TODO: Pytorch backend Implementation of Auxiliary variables.
            # y = operator(inputs, outputs, torch.as_tensor(aux_vars))
            raise NotImplementedError(
                "Model.predict() with auxiliary variable hasn't been implemented "
                "for backend pytorch."
            )
        # Clear cached Jacobians and Hessians.
        grad.clear()
        y = utils.to_numpy(y)

        callbacks.on_predict_end()
        return y

    def state_dict(self):
        return self.net.state_dict()

    # added
    def save(self, save_path, protocol="backend", verbose=0):
        tm = datetime.datetime.now()
        active_search_record_save_path = save_path + "active_search_record-" + tm.strftime("%Y-%m-%d-%H-%M") + ".pt"
        torch.save(self.active_search_record, active_search_record_save_path)

        save_path = f"{save_path}model-" + tm.strftime("%Y-%m-%d-%H-%M")
        if protocol == "pickle":
            save_path += ".pkl"
            with open(save_path, "wb") as f:
                pickle.dump(self.state_dict(), f)
        elif protocol == "backend":
            save_path += ".pt"
            checkpoint = {
                "model_state_dict": self.net.state_dict(),
                "optimizer_state_dict": self.opt.state_dict(),
                "losshistory": self.losshistory,
                "train_state": self.train_state,
                "opt_name": self.opt_name,
                "metrics_list": self.metrics_list
            }
            torch.save(checkpoint, save_path)

        if verbose > 0:
            print(
                "Epoch {}: saving model to {} ...\n".format(
                    self.train_state.epoch, save_path
                )
            )



        return save_path

    def restore(self, save_path, device=None, verbose=0):
        if verbose > 0:
            print("Restoring model from {} ...\n".format(save_path))

        # if the training device is different from the test device, the model can't be loaded
        if device is not None:
            checkpoint = torch.load(save_path, map_location=torch.device(device))
        else:
            # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            checkpoint = torch.load(save_path)
        self.net.load_state_dict(checkpoint["model_state_dict"])
        self.opt_name = checkpoint["opt_name"]
        if self.opt_name == "adam":
            self.compile(self.opt_name, lr=1e-3)
        else:
            self.compile(self.opt_name)
        # self.opt.load_state_dict(checkpoint["optimizer_state_dict"])
        self.losshistory = checkpoint["losshistory"]
        self.train_state = checkpoint["train_state"]
        self.metrics_list = checkpoint["metrics_list"]

class ParamTrainState:
    def __init__(self):
        self.epoch = 0
        self.step = 0

        # Current data
        self.X_train = None
        self.y_train = None
        self.train_aux_vars = None
        self.X_test = None
        self.y_test = None
        self.test_aux_vars = None

        # Results of current step
        # Train results
        self.loss_train = None
        self.y_pred_train = None
        # Test results
        self.loss_test = None
        self.y_pred_test = None
        self.y_std_test = None
        self.metrics_test = None

        # The best results correspond to the min train loss
        self.best_step = 0
        self.best_loss_train = np.inf
        self.best_loss_test = np.inf
        self.best_y = None
        self.best_ystd = None
        self.best_metrics = None

    def set_data_train(self, X_train, y_train, train_aux_vars=None):
        self.X_train = X_train
        self.y_train = y_train
        self.train_aux_vars = train_aux_vars

    def set_data_test(self, X_test, y_test, test_aux_vars=None):
        self.X_test = X_test
        self.y_test = y_test
        self.test_aux_vars = test_aux_vars

    def update_best(self):
        if self.best_loss_train > np.sum(self.loss_train):
            self.best_step = self.step
            self.best_loss_train = np.sum(self.loss_train)
            self.best_loss_test = np.sum(self.loss_test)
            self.best_y = self.y_pred_test
            self.best_ystd = self.y_std_test
            self.best_metrics = self.metrics_test

    def disregard_best(self):
        self.best_loss_train = np.inf


class ParamLossHistory:
    def __init__(self):
        self.steps = []
        self.loss_train = []
        self.loss_test = []
        self.metrics_test = []
        self.loss_weights = None

    def set_loss_weights(self, loss_weights):
        self.loss_weights = loss_weights

    def append(self, step, loss_train, loss_test, metrics_test):

        self.steps.append(step)
        self.loss_train.append(loss_train)
        if loss_test is None:
            loss_test = self.loss_test[-1]
        if metrics_test is None:
            metrics_test = self.metrics_test[-1]
        self.loss_test.append(loss_test)
        self.metrics_test.append(metrics_test)


class ActiveSearchRecord:
    def __init__(self):
        self.params_record = {}
        self.loss_record = {}
        self.params_sample_num_record = {}
        self.params_loss_weight_record = {}

def np2tuple(x, precison='%.4e'):
    _list = x.tolist()
    _list = [precison % x for x in _list]
    _tuple = tuple(_list)
    return _tuple

def tuple2np(x, precison=6):
    _np = np.array(x, dtype=config.real(np))
    _np = np.around(_np, precison)
    return _np

