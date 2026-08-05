from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    """Fully connected tanh network used by the JCP Burgers experiment."""

    def __init__(
        self,
        input_dim: int = 2,
        output_dim: int = 1,
        hidden_layers: int = 5,
        width: int = 5,
    ) -> None:
        super().__init__()
        sizes = [input_dim, *([width] * hidden_layers), output_dim]
        layers: list[nn.Module] = []
        for index, (in_features, out_features) in enumerate(zip(sizes[:-1], sizes[1:])):
            linear = nn.Linear(in_features, out_features)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if index < len(sizes) - 2:
                layers.append(nn.Tanh())
        self.network = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.network(xt)

    def clone(self) -> "MLP":
        return copy.deepcopy(self)


def flatten_parameters(model: nn.Module) -> np.ndarray:
    """Return parameters in stable ``named_parameters`` order on CPU."""

    arrays = [parameter.detach().cpu().reshape(-1).numpy() for parameter in model.parameters()]
    return np.concatenate(arrays).astype(np.float64, copy=False)


def parameter_shapes(model: nn.Module) -> list[torch.Size]:
    return [parameter.shape for parameter in model.parameters()]


def load_flat_parameters(model: nn.Module, vector: np.ndarray | Sequence[float]) -> None:
    """Load a flattened vector while preserving each parameter's dtype/device."""

    flat = np.asarray(vector)
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            if offset + count > flat.size:
                raise ValueError("flat parameter vector is too short")
            value = torch.as_tensor(
                flat[offset : offset + count],
                dtype=parameter.dtype,
                device=parameter.device,
            ).reshape_as(parameter)
            parameter.copy_(value)
            offset += count
    if offset != flat.size:
        raise ValueError(f"flat parameter vector has {flat.size - offset} unused values")

