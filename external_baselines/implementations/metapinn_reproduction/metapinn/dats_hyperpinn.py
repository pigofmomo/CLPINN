from __future__ import annotations

import math

import torch
from torch import nn

from .p2inn import HyperPINN


class DATSOfficialHyperPINN(HyperPINN):
    """Official DATS Burgers HyperPINN architecture under the common protocol.

    DATS configures a seven-Linear-layer coordinate PINN (six width-eight
    hidden layers) and a ``1-64-32-16-16-393`` ReLU hypernetwork. Its scalar
    input is the physical Burgers viscosity multiplied by ten. This class
    reproduces those architecture and initialization choices, while the
    isolated runner retains continuous-task sampling, common losses, point
    budgets and evaluation grid. It is not a reproduction of the DATS sampler.
    """

    def __init__(self, p_min: float = 0.01, p_max: float = 1.0):
        nn.Module.__init__(self)
        if not 0 < p_min < p_max:
            raise ValueError("expected 0 < p_min < p_max")
        self.p_min = float(p_min)
        self.p_max = float(p_max)
        self.target_sizes = [2, *([8] * 6), 1]
        self.target_parameter_count = sum(
            out_features * in_features + out_features
            for in_features, out_features in zip(
                self.target_sizes[:-1], self.target_sizes[1:]
            )
        )
        if self.target_parameter_count != 393:
            raise RuntimeError("official DATS Burgers target must have 393 parameters")
        self.hypernetwork = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, self.target_parameter_count),
        )
        for module in self.hypernetwork:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.05)

    def _official_input(self, normalized_nu: torch.Tensor) -> torch.Tensor:
        parameter = (
            0.5 * (normalized_nu + 1.0) * (self.p_max - self.p_min)
            + self.p_min
        )
        physical_nu = parameter / math.pi
        return 10.0 * physical_nu

    def forward(self, xt: torch.Tensor, normalized_nu: torch.Tensor) -> torch.Tensor:
        if normalized_nu.ndim == 1:
            normalized_nu = normalized_nu[:, None]
        if xt.ndim != 2 or xt.shape[1] != 2:
            raise ValueError("xt must have shape (batch, 2)")
        if normalized_nu.shape != (xt.shape[0], 1):
            raise ValueError("normalized_nu must contain one value per coordinate")
        return self._apply_target(
            xt, self.hypernetwork(self._official_input(normalized_nu))
        )

    def forward_fixed_parameter(
        self, xt: torch.Tensor, normalized_nu: torch.Tensor
    ) -> torch.Tensor:
        if normalized_nu.shape != (1, 1):
            raise ValueError("fixed normalized_nu must have shape (1, 1)")
        return self._apply_target(
            xt, self.hypernetwork(self._official_input(normalized_nu))
        )
