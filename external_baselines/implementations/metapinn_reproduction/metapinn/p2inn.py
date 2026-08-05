from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .burgers import BurgersProblem


class P2INN(nn.Module):
    """P²INN phase-1 architecture adapted to one Burgers parameter.

    It retains separate parameter/coordinate encoders, residual decoder blocks,
    and the parameter-coordinate modulation shift used by the official model.
    """

    def __init__(self, width: int = 50, encoder_width: int = 100):
        super().__init__()
        self.param_encoder = nn.Sequential(
            nn.Linear(1, encoder_width),
            nn.Tanh(),
            nn.Linear(encoder_width, encoder_width),
            nn.Tanh(),
            nn.Linear(encoder_width, width),
        )
        self.coord_encoder = nn.Sequential(
            nn.Linear(2, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh()
        )
        self.input_layer = nn.Linear(2 * width, width)
        self.blocks = nn.ModuleList([nn.Linear(width, width) for _ in range(5)])
        self.modulation = nn.Linear(3, width)
        self.output_layer = nn.Linear(width, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, xt: torch.Tensor, normalized_nu: torch.Tensor) -> torch.Tensor:
        if normalized_nu.ndim == 1:
            normalized_nu = normalized_nu[:, None]
        parameter_features = self.param_encoder(normalized_nu)
        coordinate_features = self.coord_encoder(xt)
        first = torch.relu(self.input_layer(torch.cat((parameter_features, coordinate_features), dim=1)))
        second = torch.relu(self.blocks[0](first))
        third = torch.relu(self.blocks[1](second) + first)
        fourth = torch.relu(self.blocks[2](third) + second)
        fifth = torch.relu(self.blocks[3](fourth) + third)
        shift = self.modulation(torch.cat((normalized_nu, xt), dim=1))
        sixth = torch.tanh(self.blocks[4](fifth) + fourth + shift)
        return self.output_layer(sixth)


class PaperShapeP2INN(P2INN):
    """Single-parameter adaptation of the official P²INN phase-1 shape.

    The published implementation uses a four-layer 150-wide equation encoder
    and a three-layer coordinate encoder before the shared width-50 manifold
    network.  ``P2INN`` above is the earlier reduced pilot; this opt-in class
    keeps that pilot reproducible while allowing a capacity-faithful check.
    """

    def __init__(self, width: int = 50, encoder_width: int = 150):
        super().__init__(width=width, encoder_width=encoder_width)
        self.param_encoder = nn.Sequential(
            nn.Linear(1, encoder_width),
            nn.Tanh(),
            nn.Linear(encoder_width, encoder_width),
            nn.Tanh(),
            nn.Linear(encoder_width, encoder_width),
            nn.Tanh(),
            nn.Linear(encoder_width, width),
        )
        self.coord_encoder = nn.Sequential(
            nn.Linear(2, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
        )
        self.reset_parameters()


class ConcatenatedPINN(nn.Module):
    """Plain parameter-concatenation baseline with similar hidden width."""

    def __init__(self, width: int = 50, hidden_layers: int = 6):
        super().__init__()
        sizes = [3, *([width] * hidden_layers), 1]
        layers: list[nn.Module] = []
        for index, (in_features, out_features) in enumerate(zip(sizes[:-1], sizes[1:])):
            layer = nn.Linear(in_features, out_features)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            if index < len(sizes) - 2:
                layers.append(nn.Tanh())
        self.network = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor, normalized_nu: torch.Tensor) -> torch.Tensor:
        if normalized_nu.ndim == 1:
            normalized_nu = normalized_nu[:, None]
        return self.network(torch.cat((xt, normalized_nu), dim=1))


class HyperPINN(nn.Module):
    """Physics-informed hypernetwork for a parameterized Burgers family.

    The hypernetwork maps the normalized PDE parameter to every weight and
    bias of a coordinate-only target PINN.  The default seven hidden layers
    of width eight for both networks follow the Burgers setup reported by
    DATS.  This is an independent, opt-in common-protocol implementation, not
    a claim that the original authors' training code is being executed.
    """

    def __init__(
        self,
        target_width: int = 8,
        target_hidden_layers: int = 7,
        hyper_width: int = 8,
        hyper_hidden_layers: int = 7,
    ):
        super().__init__()
        if min(target_width, target_hidden_layers, hyper_width, hyper_hidden_layers) <= 0:
            raise ValueError("HyperPINN widths and hidden-layer counts must be positive")
        self.target_sizes = [2, *([target_width] * target_hidden_layers), 1]
        self.target_parameter_count = sum(
            out_features * in_features + out_features
            for in_features, out_features in zip(
                self.target_sizes[:-1], self.target_sizes[1:]
            )
        )
        hyper_sizes = [1, *([hyper_width] * hyper_hidden_layers), self.target_parameter_count]
        modules: list[nn.Module] = []
        for index, (in_features, out_features) in enumerate(
            zip(hyper_sizes[:-1], hyper_sizes[1:])
        ):
            layer = nn.Linear(in_features, out_features)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            modules.append(layer)
            if index < len(hyper_sizes) - 2:
                modules.append(nn.Tanh())
        self.hypernetwork = nn.Sequential(*modules)
        self._initialize_generated_target()

    def _initialize_generated_target(self) -> None:
        """Start from a valid Xavier target PINN with small task variation.

        Direct Xavier initialization of the hypernetwork output makes every
        generated target layer small; composing seven such layers collapses
        the coordinate signal.  Biasing the final hypernetwork output toward
        one ordinary Xavier PINN gives the architecture the same viable
        starting point as the direct baselines while retaining learnable
        parameter-dependent perturbations.
        """

        initial_parts: list[torch.Tensor] = []
        for in_features, out_features in zip(
            self.target_sizes[:-1], self.target_sizes[1:]
        ):
            weights = torch.empty(out_features, in_features)
            nn.init.xavier_normal_(weights)
            initial_parts.extend((weights.reshape(-1), torch.zeros(out_features)))
        output_layer = self.hypernetwork[-1]
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("HyperPINN output layer must be linear")
        with torch.no_grad():
            nn.init.normal_(output_layer.weight, mean=0.0, std=1e-3)
            output_layer.bias.copy_(torch.cat(initial_parts))

    def forward(self, xt: torch.Tensor, normalized_nu: torch.Tensor) -> torch.Tensor:
        if normalized_nu.ndim == 1:
            normalized_nu = normalized_nu[:, None]
        if xt.ndim != 2 or xt.shape[1] != 2:
            raise ValueError("xt must have shape (batch, 2)")
        if normalized_nu.shape != (xt.shape[0], 1):
            raise ValueError("normalized_nu must contain one value per coordinate")
        flat_parameters = self.hypernetwork(normalized_nu)
        return self._apply_target(xt, flat_parameters)

    def forward_fixed_parameter(
        self, xt: torch.Tensor, normalized_nu: torch.Tensor
    ) -> torch.Tensor:
        """Generate one target network and reuse it for every coordinate."""

        if normalized_nu.shape != (1, 1):
            raise ValueError("fixed normalized_nu must have shape (1, 1)")
        return self._apply_target(xt, self.hypernetwork(normalized_nu))

    def _apply_target(
        self, xt: torch.Tensor, flat_parameters: torch.Tensor
    ) -> torch.Tensor:
        shared_parameters = flat_parameters.shape[0] == 1
        if not shared_parameters and flat_parameters.shape[0] != xt.shape[0]:
            raise ValueError("generated parameter batch must be one or match coordinates")
        hidden = xt
        offset = 0
        layer_count = len(self.target_sizes) - 1
        for layer_index, (in_features, out_features) in enumerate(
            zip(self.target_sizes[:-1], self.target_sizes[1:])
        ):
            weight_count = in_features * out_features
            weights = flat_parameters[:, offset : offset + weight_count].reshape(
                -1, out_features, in_features
            )
            offset += weight_count
            biases = flat_parameters[:, offset : offset + out_features]
            offset += out_features
            if shared_parameters:
                hidden = hidden @ weights[0].transpose(0, 1) + biases[0]
            else:
                hidden = torch.bmm(weights, hidden.unsqueeze(-1)).squeeze(-1) + biases
            if layer_index < layer_count - 1:
                hidden = torch.tanh(hidden)
        return hidden


class FixedParameterModel(nn.Module):
    def __init__(self, model: nn.Module, nu: float, nu_min: float, nu_max: float):
        super().__init__()
        self.model = model
        self.normalized_nu = 2.0 * (float(nu) - nu_min) / (nu_max - nu_min) - 1.0

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        fixed_forward = getattr(self.model, "forward_fixed_parameter", None)
        if fixed_forward is not None:
            parameter = torch.full(
                (1, 1), self.normalized_nu, dtype=xt.dtype, device=xt.device
            )
            return fixed_forward(xt, parameter)
        parameter = torch.full(
            (xt.shape[0], 1), self.normalized_nu, dtype=xt.dtype, device=xt.device
        )
        return self.model(xt, parameter)


@dataclass
class ParametricTrainSettings:
    steps: int = 2000
    task_batch_size: int = 4
    n_interior: int = 512
    n_boundary: int = 64
    learning_rate: float = 1e-3


def train_parametric_model(
    model: nn.Module,
    nu_min: float,
    nu_max: float,
    device: torch.device,
    settings: ParametricTrainSettings,
    seed: int,
) -> tuple[nn.Module, list[dict[str, float]]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    history: list[dict[str, float]] = []
    for step in range(settings.steps):
        task_nus = rng.uniform(nu_min, nu_max, settings.task_batch_size)
        losses = []
        for nu in task_nus:
            problem = BurgersProblem(float(nu), device)
            batch = problem.sample(settings.n_interior, settings.n_boundary, generator)
            fixed_model = FixedParameterModel(model, float(nu), nu_min, nu_max)
            losses.append(problem.loss(fixed_model, batch))
        total_loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == settings.steps:
            history.append(
                {"step": float(step + 1), "mean_task_loss": float(total_loss.detach().cpu())}
            )
    return model, history
