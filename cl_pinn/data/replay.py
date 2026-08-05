"""Replay-buffer state independent of PDE data assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cl_pinn.search import SearchResult
else:
    SearchResult = Any


@dataclass(frozen=True)
class ReplayDecision:
    """一次 replay 状态迁移；只描述动作，不直接修改数据集。"""

    add_parameter: tuple[str, ...] | None = None
    make_sparse: tuple[str, ...] | None = None
    make_dense: tuple[str, ...] | None = None
    changed: bool = False


@dataclass
class ReplayBuffer:
    """Track sparse parameters while permanently protecting domain corners."""

    sparse_parameters: set[tuple[str, ...]] = field(default_factory=set)
    protected_parameters: set[tuple[str, ...]] = field(default_factory=set)
    explore_new_before_replay: bool = False

    def __post_init__(self):
        # 即使从旧 checkpoint 读到了异常状态，角点也立即恢复为稠密点。
        self.sparse_parameters.difference_update(self.protected_parameters)

    def decide(self, result: SearchResult) -> ReplayDecision:
        # 三个候选分别表示：待加入的新点、当前最难的回放点、
        # 当前最容易且允许被稀疏化的稠密点。
        new = result.new
        replayed = result.replayed
        replaceable = result.replaceable
        replaceable_allowed = (
            replaceable.parameter is not None
            and replaceable.parameter not in self.protected_parameters
        )
        if (
            new.parameter is not None
            and replaceable_allowed
            and new.loss > replaceable.loss
            and (self.explore_new_before_replay or new.loss > replayed.loss)
        ):
            # 新点比可替换稠密点更难；默认还要求它比最难回放点更值得优先训练。
            return ReplayDecision(
                add_parameter=new.parameter,
                make_sparse=replaceable.parameter,
                changed=True,
            )
        if (
            replayed.parameter is not None
            and replaceable_allowed
            and replaceable.loss < replayed.loss
        ):
            # 没有加入新点时，若回放点重新变难，就用它换回一个较容易的稠密点。
            return ReplayDecision(
                make_sparse=replaceable.parameter,
                make_dense=replayed.parameter,
                changed=True,
            )
        return ReplayDecision()

    def apply(self, decision: ReplayDecision):
        # 集合只记录“当前使用稀疏采样”的参数；实际坐标替换由 ParamPDE/ParamFunction 完成。
        if (
            decision.make_sparse is not None
            and decision.make_sparse not in self.protected_parameters
        ):
            self.sparse_parameters.add(decision.make_sparse)
        if decision.make_dense is not None:
            self.sparse_parameters.discard(decision.make_dense)
        self.sparse_parameters.difference_update(self.protected_parameters)
