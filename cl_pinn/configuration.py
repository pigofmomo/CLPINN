"""Explicit, serializable configuration for CL-PINN experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json


@dataclass
class NetworkConfig:
    """网络的可序列化配置；案例脚本仍可提供自己的默认网络规模。"""

    layers: list = field(default_factory=lambda: [50, 50, 50, 50])
    activation: str = "sin"
    initializer: str = "Glorot normal"
    dtype: str = "float32"
    parameter_regularization: float | None = None


@dataclass
class SamplingConfig:
    """物理点、边界/初值点以及参数点的采样预算。"""

    strategy: str = "uniform"
    num_params: int = 1
    num_domain: int = 0
    num_boundary: int = 0
    num_initial: int = 0
    resample_every: int | None = None
    max_replay_num_params: int | None = None


@dataclass
class OptimizerConfig:
    """Adam 与 L-BFGS 两阶段训练预算。"""

    adam_iterations: int = 20_000
    adam_learning_rate: float = 1e-3
    lbfgs_iterations: int = 20_000


@dataclass
class SearchConfig:
    """参数搜索的公共超参数，不包含方程专用的权重和坐标变换函数。"""

    method: str | None = None
    bayesian_iterations: int = 10
    bayesian_kappa: float = 10.0
    bayesian_length_scale: float | None = None
    compare_bayesian: bool = True


@dataclass
class ExperimentConfig:
    """一次运行的完整显式配置，可保存到 JSON 后原样加载。"""

    case: str
    method: str
    seed: int
    output_dir: str
    network: NetworkConfig = field(default_factory=NetworkConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    metadata: dict = field(default_factory=dict)

    def validate(self):
        # 在启动训练前拒绝明显无效的预算，避免长实验运行后才暴露配置错误。
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.sampling.num_params <= 0:
            raise ValueError("sampling.num_params must be positive.")
        for name in ("num_domain", "num_boundary", "num_initial"):
            if getattr(self.sampling, name) < 0:
                raise ValueError(f"sampling.{name} cannot be negative.")
        if self.optimizer.adam_iterations < 0 or self.optimizer.lbfgs_iterations < 0:
            raise ValueError("optimizer iteration counts cannot be negative.")
        if self.network.dtype != "float32":
            raise ValueError("Project experiments require network.dtype='float32'.")
        return self

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # sort_keys 使不同运行的配置文件便于逐行比较。
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        # JSON 只保存普通字典；加载时恢复各子配置的类型和默认值。
        raw["network"] = NetworkConfig(**raw.get("network", {}))
        raw["sampling"] = SamplingConfig(**raw.get("sampling", {}))
        raw["optimizer"] = OptimizerConfig(**raw.get("optimizer", {}))
        raw["search"] = SearchConfig(**raw.get("search", {}))
        return cls(**raw).validate()
