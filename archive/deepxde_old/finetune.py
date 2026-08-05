import torch
from . import config
from .nn import initializers, activations
from . import display
from . import gradients as grad
from . import losses as losses_module
from . import metrics as metrics_module
from . import optimizers
from . import utils
from .param_model import ParamModel
from .nn.pytorch import NN
import numpy as np
import os
import matplotlib.pyplot as plt

class FinetuneModel(ParamModel):
    def __init__(self, model, finetune_layers_sizes):
        self.finetune_layers_sizes = finetune_layers_sizes
        self.net = FinetuneNet(model.net, self.finetune_layers_sizes)
        super(FinetuneModel, self).__init__(model.data, self.net)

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
            finetune_param = None
    ):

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

        self.data.param_select_strategy = "fixed"
        self.data.x_params_fixed = finetune_param.astype(config.real(np))
        self.data.resample_train_points()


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


        trainable_variables = (
                list(self.net.get_trainable_parameters()) + self.external_trainable_variables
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
                    decay=decay, # for lr decay
                    weight_decay=self.net.regularizer[1], # for l2 regularization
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
                total_loss.backward()  # time cost! 0.5s
                return total_loss

            self.opt.step(closure)

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        # Callables
        self.outputs = outputs
        self.outputs_losses_train = outputs_losses_train
        self.outputs_losses_test = outputs_losses_test
        self.train_step = train_step


class FinetuneNet(NN):
    def __init__(self, net, finetune_layers_sizes): # finetune layers sizes: [last_second_layer_dim, hidden_dim1, hidden_dim2, ..., output_dim]
        super(FinetuneNet, self).__init__()
        self.net = net # freeze layers
        self.finetune_layers_sizes = finetune_layers_sizes
        self.linears = torch.nn.ModuleList() # trainable layers
        self.activation = activations.get("sin")
        initializer = initializers.get("Glorot normal")
        initializer_zero = initializers.get("zeros")


        for i in range(1, len(finetune_layers_sizes)):
            self.linears.append(
                torch.nn.Linear(
                    finetune_layers_sizes[i - 1], finetune_layers_sizes[i], dtype=config.real(torch)
                )
            )
            initializer(self.linears[-1].weight)
            initializer_zero(self.linears[-1].bias)

    def forward(self, inputs):
        x = inputs

        if self.net._input_transform is not None:
            x = self.net._input_transform(x)

        # x_id
        for j, linear in enumerate(self.net.linears[:-1]):
            x = (
                self.net.activation[j](linear(x))
                if isinstance(self.net.activation, list)
                else self.net.activation(linear(x))
            )
        x_id = self.net.linears[-1](x)

        # x_res
        x = self.activation(x)
        for j, linear in enumerate(self.linears[:-1]):
            x = self.activation(linear(x))
        x_res = self.linears[-1](x)

        x = x_id + x_res
        if self.net._output_transform is not None:
            x = self.net._output_transform(inputs, x)

        return x

    def get_trainable_parameters(self):
        return list(self.linears.parameters())

def finetune_pde(config, pretrain_model_dir, get_model,
                 finetune_layers_sizes, finetune_param, metric_list, model_dir,
                 adam_iters, lbfgs_iters, evaluate_func, plot_func):

    model = get_model(config)
    model.restore(pretrain_model_dir)
    finetune_model = FinetuneModel(model, finetune_layers_sizes)
    finetune_model.net.regularizer = None
    print("pretrain model loss:")
    model.test_param(finetune_param[np.newaxis, :])

    finetune_model.compile("adam", lr=0.001, finetune_param=finetune_param[np.newaxis, :])

    print("error before fine-tuning:")
    errors, Y_pred_grid, Y_true_grid = evaluate_func(model, finetune_param, metric_list)
    plot_func(Y_pred_grid, Y_true_grid, model_dir, finetune_param, pic_tile="pretrain_")

    losshistory, train_state = finetune_model.train(iterations=adam_iters)
    train_time_adam = model.get_time_cost()

    finetune_model.net.regularizer = None
    finetune_model.compile("L-BFGS-B", finetune_param=finetune_param[np.newaxis, :])
    losshistory, train_state = finetune_model.train(iterations=lbfgs_iters)
    train_time_lbfgs = model.get_time_cost()

    print("error after fine-tuning:")
    errors, Y_pred_grid, Y_true_grid = evaluate_func(finetune_model, finetune_param, metric_list)
    plot_func(Y_pred_grid, Y_true_grid, model_dir, finetune_param, pic_tile="finetune_")
    plt.show()

    if not os.path.exists(model_dir):
        os.mkdir(model_dir)
    model.save(model_dir)

    # save loss history, train time
    # compare with non-pretrain single PINN
    # use picture: before finetune and after finetune and use a single PINN
