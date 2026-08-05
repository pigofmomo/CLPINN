"""PyTorch network for separating coordinate and parameter features."""

from __future__ import annotations

import torch

from deepxde.nn import activations, initializers
from deepxde.nn.pytorch.nn import NN


class ParamFNN(NN):
    """A fully connected network with coordinate and parameter branches.

    ``layer_sizes`` uses the submitted experiment format.  For example,
    ``[[[2, 30], [1, 30]], 30, 30, 1]`` creates a coordinate branch, a
    parameter branch, and shared hidden/output layers.

    The project uniformly uses float32.
    """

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
        self._validate_layer_sizes(layer_sizes)

        self.layer_sizes = layer_sizes
        self.coords_layer_sizes = list(layer_sizes[0][0])
        self.params_layer_sizes = list(layer_sizes[0][1])
        # 两个分支的末端特征拼接后进入共享主干，因此共享层输入宽度是二者之和。
        self.shared_layer_sizes = [
            self.coords_layer_sizes[-1] + self.params_layer_sizes[-1],
            *layer_sizes[1:],
        ]
        self.activation = activations.get(activation)
        self.kernel_initializer = kernel_initializer
        self.dtype = dtype

        initializer = initializers.get(kernel_initializer)
        initializer_zero = initializers.get("zeros")

        self.linears_coords = self._make_layers(
            self.coords_layer_sizes, initializer, initializer_zero
        )
        self.linears_params = self._make_layers(
            self.params_layer_sizes, initializer, initializer_zero
        )
        self.linears_shared = self._make_layers(
            self.shared_layer_sizes, initializer, initializer_zero
        )

    @staticmethod
    def _validate_layer_sizes(layer_sizes) -> None:
        if not isinstance(layer_sizes, (list, tuple)) or len(layer_sizes) < 2:
            raise ValueError("layer_sizes must define branches and an output layer.")
        branches = layer_sizes[0]
        if not isinstance(branches, (list, tuple)) or len(branches) != 2:
            raise ValueError(
                "layer_sizes[0] must contain coordinate and parameter branches."
            )
        for name, branch in zip(("coordinate", "parameter"), branches):
            if not isinstance(branch, (list, tuple)) or len(branch) < 2:
                raise ValueError(f"The {name} branch must contain at least two sizes.")
            if any(not isinstance(size, int) or size <= 0 for size in branch):
                raise ValueError(f"The {name} branch sizes must be positive integers.")
        if any(not isinstance(size, int) or size <= 0 for size in layer_sizes[1:]):
            raise ValueError("Shared layer sizes must be positive integers.")

    def _make_layers(self, sizes, initializer, initializer_zero):
        layers = torch.nn.ModuleList()
        for input_size, output_size in zip(sizes[:-1], sizes[1:]):
            layer = torch.nn.Linear(input_size, output_size, dtype=self.dtype)
            initializer(layer.weight)
            initializer_zero(layer.bias)
            layers.append(layer)
        return layers

    def forward(self, inputs):
        features = inputs
        if self._input_transform is not None:
            features = self._input_transform(features)

        coords_dim = self.coords_layer_sizes[0]
        expected_dim = coords_dim + self.params_layer_sizes[0]
        if features.ndim != 2 or features.shape[1] != expected_dim:
            raise ValueError(
                f"Expected inputs with shape (n, {expected_dim}), got "
                f"{tuple(features.shape)}."
            )

        # 输入约定为 [坐标..., 参数...]；切分位置由坐标分支的输入维度唯一确定。
        coords = features[:, :coords_dim]
        params = features[:, coords_dim:]

        # 坐标和参数先独立编码，避免参数信号在第一层直接被高维坐标特征淹没。
        for layer in self.linears_coords:
            coords = self.activation(layer(coords))
        for layer in self.linears_params:
            params = self.activation(layer(params))

        # 分支特征只在这里融合，之后的共享主干共同预测 PDE 解的所有输出分量。
        shared = torch.cat((coords, params), dim=1)
        for layer in self.linears_shared[:-1]:
            shared = self.activation(layer(shared))
        outputs = self.linears_shared[-1](shared)

        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)
        return outputs

    def get_regularized_parameters(self):
        """Return parameter-branch variables and all remaining variables."""
        # ParamModel 依靠这一显式分组只正则/冻结参数分支；普通 FNN 没有该接口。
        regularized = list(self.linears_params.parameters())
        unregularized = [
            *self.linears_coords.parameters(),
            *self.linears_shared.parameters(),
        ]
        return regularized, unregularized
