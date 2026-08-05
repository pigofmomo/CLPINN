"""Compatibility implementation of the submitted continuous Bayesian search."""

from __future__ import annotations

import numpy as np

from cl_pinn.data.utils import np2tuple, tuple2np

from .base import SearchCandidate, SearchResult


class LegacyContinuousBayesianSearch:
    """Continuous GP-UCB followed by nearest-grid alignment.

    This is the paper-compatible default: optimize GP-UCB continuously, then
    align the proposal to the nearest untrained point on the experiment grid.
    """

    def __init__(
        self,
        *,
        kappa=2.576,
        length_scale=None,
        n_iter=10,
        transform=None,
        inverse_transform=None,
        random_state=None,
        proposal_mode="best_observed",
        diversity_strength=0.0,
        diversity_radius=0.1,
        grid_coverage_weight=0.0,
        coverage_include_corners=True,
        use_observed_selected_loss=False,
    ):
        self.kappa = kappa
        self.length_scale = length_scale
        self.n_iter = n_iter
        self.transform = transform or (lambda values: values)
        self.inverse_transform = inverse_transform or (lambda values: values)
        self.random_state = random_state
        if proposal_mode not in {"best_observed", "final_ucb"}:
            raise ValueError(f"Unknown continuous Bayesian proposal mode: {proposal_mode}")
        self.proposal_mode = proposal_mode
        self.diversity_strength = float(diversity_strength)
        self.diversity_radius = float(diversity_radius)
        self.grid_coverage_weight = float(grid_coverage_weight)
        self.coverage_include_corners = bool(coverage_include_corners)
        self.use_observed_selected_loss = bool(use_observed_selected_loss)
        if self.diversity_strength < 0:
            raise ValueError("diversity_strength must be non-negative")
        if self.diversity_radius <= 0:
            raise ValueError("diversity_radius must be positive")
        if not 0 <= self.grid_coverage_weight <= 1:
            raise ValueError("grid_coverage_weight must be between 0 and 1")
        self.last_trace = None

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
        from bayes_opt import BayesianOptimization, UtilityFunction
        from bayes_opt.util import acq_max, ensure_rng

        grid = np.asarray(grid_points, dtype=np.float32)
        trained = set(trained_parameters)
        replayed = set(replayed_parameters)
        corners = {tuple(point) for point in np.asarray(corner_points).tolist()}
        observed = np.asarray(
            [tuple2np(key) for key in sorted(trained)], dtype=np.float32
        )
        observed = observed.reshape(-1, grid.shape[1])
        # GP 在变换后的连续参数空间中工作，例如 Burgers/Schaffer 可使用 log 坐标。
        transformed = np.asarray(self.transform(observed.copy()), dtype=np.float32)
        if self.coverage_include_corners:
            coverage_reference = transformed
        else:
            # 角点是初始化时强制加入的锚点；可选择不让它们影响后续覆盖度计算。
            coverage_reference = np.asarray(
                [
                    transformed[index]
                    for index, point in enumerate(observed)
                    if tuple(point.tolist()) not in corners
                ],
                dtype=np.float32,
            ).reshape(-1, grid.shape[1])
        grid_transformed = np.asarray(
            self.transform(grid.copy()), dtype=np.float32
        )
        names = [f"x{i}" for i in range(grid.shape[1])]
        bounds = {
            name: (
                float(grid_transformed[:, index].min()),
                float(grid_transformed[:, index].max()),
            )
            for index, name in enumerate(names)
        }
        updated = {}
        best_replayed = SearchCandidate(None, 0.0)
        replaceable = SearchCandidate(None, 1e10)

        def score(raw, point):
            # 变换后的 score 只用于搜索和 replay 决策，updated 中仍保留原始 loss。
            return float(loss_transform(raw, point)) if loss_transform else float(raw)

        observed_scores = []
        # 先重新评估当前训练集，为 GP、最难回放点和最易替换点提供同一时刻的观测。
        for point in observed:
            key = np2tuple(point)
            raw = float(evaluate_loss(key))
            updated[key] = [*loss_history.get(key, []), raw]
            compared = score(raw, point)
            observed_scores.append(compared)
            if key in replayed and compared > best_replayed.loss:
                best_replayed = SearchCandidate(key, compared)
            if key not in replayed and tuple(point.tolist()) not in corners and compared < replaceable.loss:
                replaceable = SearchCandidate(key, compared)

        objective_evaluations = []

        def objective(**kwargs):
            # bayes_opt 给出变换空间中的连续点；PDE 评估前必须逆变换回真实参数。
            transformed_point = np.asarray(
                [kwargs[name] for name in names], dtype=np.float32
            )
            point = np.asarray(
                self.inverse_transform(transformed_point.copy()), dtype=np.float32
            )
            raw = float(evaluate_loss(np2tuple(point)))
            compared = score(raw, point)
            objective_evaluations.append(
                {
                    "order": len(objective_evaluations),
                    "transformed_parameter": transformed_point.tolist(),
                    "parameter": point.tolist(),
                    "raw_loss": raw,
                    "search_score": compared,
                }
            )
            return compared

        optimizer = BayesianOptimization(
            f=objective,
            pbounds=bounds,
            allow_duplicate_points=True,
            random_state=self.random_state,
            verbose=0,
        )
        if self.length_scale is not None:
            # length_scale 可按参数维度分别设置，处理多维参数尺度差异。
            optimizer._gp.kernel.set_params(length_scale=self.length_scale)
        # 已训练参数作为初始观测注册，不重复消耗 BO 的 n_iter 查询预算。
        for point, target in zip(transformed, observed_scores):
            optimizer.register(
                params={name: float(point[index]) for index, name in enumerate(names)},
                target=float(target),
            )
        optimizer.maximize(
            init_points=0,
            n_iter=self.n_iter,
            acquisition_function=UtilityFunction(kind="ucb", kappa=self.kappa),
        )

        if self.proposal_mode == "final_ucb":
            # final_ucb 重新在最终 GP 上优化 UCB；best_observed 则沿用 BO 查询中
            # 已观察到的最大 target。两种模式必须在实验配置中明确区分。
            optimizer._gp.fit(optimizer._space.params, optimizer._space.target)
            final_utility = UtilityFunction(kind="ucb", kappa=self.kappa)
            transformed_bounds = np.asarray(
                [bounds[name] for name in names], dtype=np.float64
            )
            target_values = np.asarray(optimizer._space.target, dtype=np.float64)
            target_scale = max(
                float(np.ptp(target_values)),
                float(np.std(target_values)),
                1e-12,
            )
            transformed_span = np.maximum(
                transformed_bounds[:, 1] - transformed_bounds[:, 0], 1e-12
            )

            def proposal_utility(values, gp, y_max):
                base = np.asarray(
                    final_utility.utility(values, gp=gp, y_max=y_max),
                    dtype=np.float64,
                )
                if self.diversity_strength == 0 or len(transformed) == 0:
                    return base
                # 在归一化参数空间计算到训练点的距离，惩罚过度聚集的连续建议。
                values_2d = np.atleast_2d(values).astype(np.float64)
                distances = np.linalg.norm(
                    (values_2d[:, None, :] - transformed[None, :, :])
                    / transformed_span[None, None, :],
                    axis=2,
                )
                nearest = np.min(distances, axis=1)
                local_density = np.exp(
                    -0.5 * np.square(nearest / self.diversity_radius)
                )
                return base - self.diversity_strength * target_scale * local_density

            continuous_transformed = acq_max(
                proposal_utility,
                optimizer._gp,
                float(np.max(optimizer._space.target)),
                transformed_bounds,
                ensure_rng(self.random_state),
                n_warmup=4096,
                n_iter=32,
            ).astype(np.float32)
        else:
            continuous_transformed = np.asarray(
                [optimizer.max["params"][name] for name in names],
                dtype=np.float32,
            )
        continuous = np.asarray(
            self.inverse_transform(continuous_transformed.copy()), dtype=np.float32
        )
        # 连续最优点不能直接加入训练集：按真实参数距离投影到最近的未训练网格点。
        order = np.argsort(np.linalg.norm(grid - continuous[None, :], axis=1))
        selected = next(
            (np2tuple(grid[index]) for index in order if np2tuple(grid[index]) not in trained),
            None,
        )
        candidate_indices = [
            index for index, point in enumerate(grid) if np2tuple(point) not in trained
        ]
        candidate_trace = []
        if candidate_indices:
            # 对所有未训练网格点统一计算 GP-UCB，既用于审计，也可与覆盖度联合排序。
            candidate_transformed = np.asarray(
                self.transform(grid[candidate_indices].copy()), dtype=np.float32
            )
            mean, std = optimizer._gp.predict(candidate_transformed, return_std=True)
            mean = np.asarray(mean, dtype=np.float32)
            std = np.asarray(std, dtype=np.float32)
            acquisition = mean + self.kappa * std
            grid_span = np.maximum(
                np.ptp(grid_transformed, axis=0).astype(np.float64), 1e-12
            )
            distance_reference = coverage_reference
            if len(distance_reference) == 0:
                distance_reference = transformed
            distances = np.linalg.norm(
                (candidate_transformed[:, None, :] - distance_reference[None, :, :])
                / grid_span[None, None, :],
                axis=2,
            )
            novelty = np.min(distances, axis=1)

            def normalize(values):
                # UCB 与距离量纲不同，先各自缩放到 [0, 1] 再线性组合。
                values = np.asarray(values, dtype=np.float64)
                width = float(np.ptp(values))
                if width <= 1e-12:
                    return np.zeros_like(values)
                return (values - np.min(values)) / width

            acquisition_normalized = normalize(acquisition)
            novelty_normalized = normalize(novelty)
            projection_utility = (
                (1.0 - self.grid_coverage_weight) * acquisition_normalized
                + self.grid_coverage_weight * novelty_normalized
            )
            if self.grid_coverage_weight > 0:
                # coverage 权重大于零时，最终离散点由“预测难度 + 参数覆盖”共同决定。
                selected_local = int(np.argmax(projection_utility))
                selected = np2tuple(grid[candidate_indices[selected_local]])
            candidate_trace = [
                {
                    "parameter": grid[index].tolist(),
                    "mean": float(mean[local]),
                    "std": float(std[local]),
                    "acquisition": float(acquisition[local]),
                    "acquisition_normalized": float(acquisition_normalized[local]),
                    "novelty": float(novelty[local]),
                    "novelty_normalized": float(novelty_normalized[local]),
                    "projection_utility": float(projection_utility[local]),
                }
                for local, index in enumerate(candidate_indices)
            ]

        if selected is None:
            best_new = SearchCandidate(None, 0.0)
        else:
            predicted = float(
                optimizer._gp.predict(
                    np.asarray(
                        self.transform(tuple2np(selected)[None, :]),
                        dtype=np.float32,
                    )
                )[0]
            )
            selected_raw = float(evaluate_loss(selected))
            selected_observed = score(selected_raw, tuple2np(selected))
            # 默认沿用 GP 预测值参与 replay 比较；可选开关允许改用新点真实观测值。
            best_new = SearchCandidate(
                selected,
                selected_observed if self.use_observed_selected_loss else predicted,
            )
            updated[selected] = [selected_raw]
        result = SearchResult(best_new, best_replayed, replaceable)
        fitted_kernel = getattr(optimizer._gp, "kernel_", None)
        fitted_length_scale = getattr(fitted_kernel, "length_scale", None)
        # 保存连续建议、离散投影、每次 BO 查询和全部候选分数，支持事后审计。
        self.last_trace = {
            "mode": "legacy_continuous",
            "settings": {
                "kappa": float(self.kappa),
                # 该值只是每次主动搜索事件中新建 GP 的初值；连续 BO 拟合时
                # sklearn 会优化 kernel 超参数，实际值另存于 length_scale_fitted。
                "length_scale": (
                    None
                    if self.length_scale is None
                    else np.asarray(self.length_scale).tolist()
                ),
                "length_scale_initial": (
                    None
                    if self.length_scale is None
                    else np.asarray(self.length_scale).tolist()
                ),
                "length_scale_fitted": (
                    None
                    if fitted_length_scale is None
                    else np.asarray(fitted_length_scale).tolist()
                ),
                "gp_kernel_initial": str(optimizer._gp.kernel),
                "gp_kernel_fitted": (
                    None if fitted_kernel is None else str(fitted_kernel)
                ),
                "gp_hyperparameter_optimizer": str(optimizer._gp.optimizer),
                "gp_recreated_each_search_event": True,
                "n_iter": int(self.n_iter),
                "random_state": self.random_state,
                "proposal_mode": self.proposal_mode,
                "diversity_strength": self.diversity_strength,
                "diversity_radius": self.diversity_radius,
                "grid_coverage_weight": self.grid_coverage_weight,
                "coverage_include_corners": self.coverage_include_corners,
                "use_observed_selected_loss": self.use_observed_selected_loss,
                "bounds": bounds,
            },
            "counts": {
                "grid": int(len(grid)),
                "trained": int(len(trained)),
                "replayed": int(len(replayed)),
                "optimizer_evaluations": int(len(objective_evaluations)),
            },
            "observations": [
                {
                    "parameter": point.tolist(),
                    "transformed_parameter": transformed[index].tolist(),
                    "raw_loss": float(updated[np2tuple(point)][-1]),
                    "search_score": float(observed_scores[index]),
                }
                for index, point in enumerate(observed)
            ],
            "optimizer_evaluations": objective_evaluations,
            "continuous_optimum_transformed": continuous_transformed.tolist(),
            "continuous_optimum": continuous.tolist(),
            "candidates": candidate_trace,
            "selection": {
                "new": {"parameter": best_new.parameter, "score": best_new.loss},
                "replayed": {
                    "parameter": best_replayed.parameter,
                    "score": best_replayed.loss,
                },
                "replaceable": {
                    "parameter": replaceable.parameter,
                    "score": replaceable.loss,
                },
            },
        }
        return updated, result
