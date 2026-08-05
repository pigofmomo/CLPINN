"""Exhaustive greedy search over a discrete parameter grid."""

from __future__ import annotations

import numpy as np

from cl_pinn.data.utils import np2tuple

from .base import SearchCandidate, SearchResult


class GreedySearch:
    """Select the highest-loss untrained grid point.

    The result also reports the highest-loss replayed point and the lowest-loss
    trained non-corner point. Those fields are unused by plain greedy search but
    preserve the information required by the later replay migration.
    """

    def search(
        self,
        grid_points,
        corner_points,
        trained_parameters,
        replayed_parameters,
        loss_history,
        evaluate_loss,
        *,
        loss_transform=None,
    ):
        trained = set(trained_parameters)
        replayed = set(replayed_parameters)
        corners = {tuple(point) for point in np.asarray(corner_points).tolist()}
        updated_history = {}

        best_new = SearchCandidate(None, 0.0)
        best_replayed = SearchCandidate(None, 0.0)
        replaceable = SearchCandidate(None, 1e10)

        # AG 穷举整个离散网格；这也是它比 BO 查询次数更多的根本原因。
        for point in np.asarray(grid_points):
            key = np2tuple(point)
            raw_loss = float(evaluate_loss(key))
            if key in trained:
                updated_history[key] = [*loss_history.get(key, []), raw_loss]

            compared_loss = (
                float(loss_transform(raw_loss, point))
                if loss_transform is not None
                else raw_loss
            )
            # 三类候选的方向不同：新点/回放点取最大，待稀疏化稠密点取最小。
            if key not in trained and compared_loss > best_new.loss:
                best_new = SearchCandidate(key, compared_loss)
            elif key in replayed and compared_loss > best_replayed.loss:
                best_replayed = SearchCandidate(key, compared_loss)

            if (
                key in trained
                and key not in replayed
                and tuple(point.tolist()) not in corners
                and compared_loss < replaceable.loss
            ):
                replaceable = SearchCandidate(key, compared_loss)

        if best_new.parameter is not None:
            # 沿用投稿实现：新选点的原始 loss 单独作为该参数历史的第一项保存。
            updated_history[best_new.parameter] = [
                float(evaluate_loss(best_new.parameter))
            ]

        return updated_history, SearchResult(best_new, best_replayed, replaceable)
