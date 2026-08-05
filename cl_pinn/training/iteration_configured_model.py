"""DeepXDE model compatibility for per-stage L-BFGS iteration limits."""

from __future__ import annotations

from contextlib import contextmanager

from deepxde import Model, optimizers


class IterationConfiguredModel(Model):
    """Make ``train(iterations=...)`` control external L-BFGS again.

    The submitted project used an older DeepXDE ``Model`` that copied the
    requested training iterations into the global L-BFGS options before each
    stage. Current DeepXDE ignores ``iterations`` for external optimizers and
    otherwise uses its process-wide default (15,000). This compatibility layer
    restores the submitted behavior without modifying the upstream snapshot.
    """

    def __init__(self, data, net):
        super().__init__(data, net)
        self.last_lbfgs_run = None

    @staticmethod
    def _requested_iterations(args, kwargs):
        iterations = kwargs.get("iterations")
        if iterations is None and args:
            iterations = args[0]
        if iterations is None:
            iterations = kwargs.get("epochs")
        return iterations

    @staticmethod
    def _optimizer_iteration_count(optimizer):
        if optimizer is None:
            return None
        state = optimizer.state_dict().get("state", {})
        for item in state.values():
            if isinstance(item, dict) and "n_iter" in item:
                return int(item["n_iter"])
        return None

    @contextmanager
    def _lbfgs_iteration_limit(self, maxiter):
        if isinstance(maxiter, bool) or int(maxiter) != maxiter or maxiter <= 0:
            raise ValueError("L-BFGS iterations must be a positive integer.")
        maxiter = int(maxiter)

        options = optimizers.LBFGS_options
        # DeepXDE 的 L-BFGS_options 是进程级全局字典；进入阶段前完整备份，
        # 退出时恢复，避免影响同一进程后续实验。
        original_options = dict(options)
        original_param_groups = [dict(group) for group in self.opt.param_groups]
        original_step = getattr(self.opt, "step", None)
        optimizer_had_own_step = "step" in getattr(self.opt, "__dict__", {})
        starting_iterations = self._optimizer_iteration_count(self.opt) or 0

        # 按原 maxfun/maxiter 比例缩放函数调用预算，保持历史停止条件的相对关系。
        maxfun_ratio = original_options["maxfun"] / original_options["maxiter"]
        options["maxiter"] = maxiter
        options["maxfun"] = max(1, int(maxiter * maxfun_ratio))
        options["iter_per_step"] = min(1000, maxiter)
        options["fun_per_step"] = max(
            1,
            options["maxfun"] * options["iter_per_step"] // options["maxiter"],
        )

        # optimizer 在 compile() 时已经创建，需要同步更新每次 step 的局部迭代上限。
        chunk_size = options["iter_per_step"]
        for group in self.opt.param_groups:
            group["max_iter"] = chunk_size
            group["max_eval"] = options["fun_per_step"]
            group["line_search_fn"] = None

        # 单次 torch step 可能先达到 max_eval；下一次若仍使用完整 chunk 会超过
        # 作者请求的总步数，因此每次调用前按“剩余迭代数”重新收紧上限。
        if original_step is not None:
            def limited_step(closure):
                current = self._optimizer_iteration_count(self.opt) or 0
                remaining = maxiter - (current - starting_iterations)
                current_chunk = min(chunk_size, max(1, remaining))
                current_max_eval = max(1, int(current_chunk * maxfun_ratio))
                for group in self.opt.param_groups:
                    group["max_iter"] = current_chunk
                    group["max_eval"] = current_max_eval
                    group["line_search_fn"] = None
                return original_step(closure)

            self.opt.step = limited_step

        try:
            yield
        finally:
            # 无论正常结束还是训练异常，都恢复 DeepXDE 全局选项和 optimizer 参数组。
            options.clear()
            options.update(original_options)
            if original_step is not None:
                if optimizer_had_own_step:
                    self.opt.step = original_step
                else:
                    del self.opt.step
            for group, original_group in zip(
                self.opt.param_groups, original_param_groups
            ):
                group.clear()
                group.update(original_group)

    def train(self, *args, **kwargs):
        requested = self._requested_iterations(args, kwargs)
        if self.opt_name != "L-BFGS":
            self.last_lbfgs_run = None
            return super().train(*args, **kwargs)
        if requested is None:
            raise ValueError("No iterations for L-BFGS.")

        start_step = int(self.train_state.step)
        start_optimizer_iterations = self._optimizer_iteration_count(self.opt) or 0
        # 仅在当前 L-BFGS 阶段临时覆盖上限，Adam 和其他模型不受影响。
        with self._lbfgs_iteration_limit(requested):
            result = super().train(*args, **kwargs)

        final_optimizer_iterations = self._optimizer_iteration_count(self.opt)
        optimizer_iterations = (
            None
            if final_optimizer_iterations is None
            else final_optimizer_iterations - start_optimizer_iterations
        )
        completed_steps = int(self.train_state.step) - start_step
        self.last_lbfgs_run = {
            "requested_maxiter": int(requested),
            "line_search_fn_effective": None,
            "completed_steps": completed_steps,
            "optimizer_iterations": optimizer_iterations,
            "stopped_early": optimizer_iterations is not None
            and optimizer_iterations < int(requested),
        }
        return result
