"""Fully connected PyTorch network with an explicit dtype."""

from __future__ import annotations

import torch

from deepxde.nn import activations, initializers
from deepxde.nn.pytorch.nn import NN


class FNN(NN):
    """Upstream-style FNN with an explicit compatibility dtype."""

    def __init__(
        self,
        layer_sizes,
        activation,
        kernel_initializer,
        *,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if dtype != torch.float32:
            raise ValueError("cl_pinn networks require torch.float32.")
        if len(layer_sizes) < 2 or any(
            not isinstance(size, int) or size <= 0 for size in layer_sizes
        ):
            raise ValueError("layer_sizes must contain positive integer sizes.")
        self.layer_sizes = list(layer_sizes)
        self.activation = activations.get(activation)
        self.kernel_initializer = kernel_initializer
        initializer = initializers.get(kernel_initializer)
        initializer_zero = initializers.get("zeros")
        self.linears = torch.nn.ModuleList()
        # 普通 FNN 不区分坐标和 PDE 参数：调用方已把二者拼接为一个输入向量。
        for input_size, output_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            layer = torch.nn.Linear(input_size, output_size, dtype=dtype)
            initializer(layer.weight)
            initializer_zero(layer.bias)
            self.linears.append(layer)

    def forward(self, inputs):
        features = inputs
        # 输入/输出变换沿用 DeepXDE 接口，例如硬约束边界条件可能在这里实现。
        if self._input_transform is not None:
            features = self._input_transform(features)
        for layer in self.linears[:-1]:
            features = self.activation(layer(features))
        outputs = self.linears[-1](features)
        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)
        return outputs
