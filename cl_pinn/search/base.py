"""Interfaces and result types for parameter search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


LossEvaluator = Callable[[tuple[str, ...]], float]


@dataclass(frozen=True)
class SearchCandidate:
    """参数候选及其用于比较的分数；该分数不一定等于原始 physics loss。"""

    parameter: tuple[str, ...] | None
    loss: float


@dataclass(frozen=True)
class SearchResult:
    """一次搜索同时返回新增、最难回放和可替换稠密三个候选。"""

    new: SearchCandidate
    replayed: SearchCandidate
    replaceable: SearchCandidate

    def as_legacy_list(self):
        """Return the list layout consumed by submitted data code."""
        # 保留第一次投稿数据类读取的三元素顺序，重构后不能交换。
        return [
            [self.new.parameter, self.new.loss],
            [self.replayed.parameter, self.replayed.loss],
            [self.replaceable.parameter, self.replaceable.loss],
        ]
