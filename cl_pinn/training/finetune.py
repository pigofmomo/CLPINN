"""Residual fine-tuning on a frozen pretrained network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from deepxde import optimizers
from deepxde.nn import activations, initializers
from deepxde.nn.pytorch.nn import NN

from cl_pinn.data.samplers import FixedSampler

from .param_model import ParamModel


class FinetuneNet(NN):
    def __init__(self, base_net, layer_sizes):
        super().__init__()
        if not hasattr(base_net, "linears"):
            raise TypeError("FinetuneNet currently requires an FNN-style base network.")
        if len(layer_sizes) < 2:
            raise ValueError("Fine-tuning layers must include input and output sizes.")
        self.base_net = base_net
        # 预训练参数化 PINN 完全冻结；微调只学习下方新建的小 residual head。
        self.base_net.requires_grad_(False)
        self.layer_sizes = list(layer_sizes)
        self.activation = activations.get("sin")
        dtype = next(base_net.parameters()).dtype
        initializer = initializers.get("Glorot normal")
        initializer_zero = initializers.get("zeros")
        self.linears = torch.nn.ModuleList()
        for input_size, output_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            layer = torch.nn.Linear(input_size, output_size, dtype=dtype)
            initializer(layer.weight)
            initializer_zero(layer.bias)
            self.linears.append(layer)

    def forward(self, inputs):
        features = inputs
        if self.base_net._input_transform is not None:
            features = self.base_net._input_transform(features)
        hidden = features
        for layer in self.base_net.linears[:-1]:
            hidden = self.base_net.activation(layer(hidden))
        # identity 是基础模型预测；residual 从基础模型末层隐藏特征出发学习修正量。
        identity = self.base_net.linears[-1](hidden)

        residual = self.activation(hidden)
        for layer in self.linears[:-1]:
            residual = self.activation(layer(residual))
        residual = self.linears[-1](residual)
        # 最终输出遵循 ResNet 形式：预训练解 + 单参数残差修正。
        outputs = identity + residual
        if self.base_net._output_transform is not None:
            outputs = self.base_net._output_transform(inputs, outputs)
        return outputs

    def get_trainable_parameters(self):
        return list(self.linears.parameters())


class FinetuneModel(ParamModel):
    def __init__(self, model, finetune_layer_sizes):
        self.pretrained_model = model
        super().__init__(model.data, FinetuneNet(model.net, finetune_layer_sizes))

    def compile(self, *args, finetune_param=None, **kwargs):
        result = super().compile(*args, **kwargs)
        optimizer = args[0] if args else kwargs.get("optimizer")
        if optimizer == "L-BFGS-B":
            optimizer = "L-BFGS"
        learning_rate = kwargs.get("lr")
        # 重建 optimizer，确保其中只有 residual head，不会意外更新冻结的基础网络。
        parameters = self.net.get_trainable_parameters()
        self.opt, self.lr_scheduler = optimizers.get(
            parameters,
            optimizer,
            learning_rate=learning_rate,
            decay=kwargs.get("decay"),
        )
        if finetune_param is not None:
            # 微调固定到一个参数点，关闭原模型的动态参数选择和 replay。
            self.data.param_select_strategy = "fixed"
            self.data.parameter_sampler = FixedSampler()
            self.data.x_params_fixed = np.asarray(finetune_param, dtype=np.float32)
            self.data.resample_train_points()
        return result


def finetune_pde(
    config,
    pretrain_model_dir,
    get_model,
    finetune_layers_sizes,
    finetune_param,
    metric_list,
    model_dir,
    adam_iters,
    lbfgs_iters,
    evaluate_func,
    plot_func,
):
    model = get_model(config)
    model.restore(pretrain_model_dir)
    parameter = np.asarray(finetune_param, dtype=np.float32)[None, :]
    finetune_model = FinetuneModel(model, finetune_layers_sizes)
    finetune_model.compile("adam", lr=0.001, finetune_param=parameter)
    finetune_model.train(iterations=adam_iters)
    if lbfgs_iters:
        finetune_model.compile("L-BFGS", finetune_param=parameter)
        finetune_model.train(iterations=lbfgs_iters)
    errors, predicted, truth = evaluate_func(
        finetune_model, finetune_param, metric_list
    )
    output = Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)
    plot_func(predicted, truth, str(output), finetune_param, pic_tile="finetune_")
    finetune_model.save(str(output / "model"))
    return finetune_model, errors
