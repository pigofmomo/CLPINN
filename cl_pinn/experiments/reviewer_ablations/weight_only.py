"""Opt-in fixed-parameter weight-only control for the reviewer factorial."""

from __future__ import annotations

from types import MethodType


def configure_fixed_weight_refresh(model):
    """Keep a materialized fixed set while refreshing Eq. (4) loss history.

    The normal active-CL training hook is reused for periodic refreshes, but
    the replacement search only evaluates parameters already in training.
    Therefore it performs no BO candidate queries and cannot change the set.
    """

    model.data.train_next_batch()
    model.data.param_select_strategy = "active_cl"
    model.data.parameter_sampler = None

    def refresh_only(self):
        updated = {}
        observations = []
        for parameter in self.data.x_param_coords_dict:
            raw = float(self.get_param_residue(parameter))
            updated[parameter] = [
                *self.data.x_param_loss_dict.get(parameter, []),
                raw,
            ]
            observations.append(
                {"parameter": list(parameter), "raw_loss": raw, "search_score": raw}
            )
        self._bayesian_search.last_trace = {
            "mode": "fixed_weight_refresh",
            "counts": {
                "trained": len(updated),
                "optimizer_evaluations": 0,
                "candidate_evaluations": 0,
            },
            "observations": observations,
            "selection": {
                "new": {"parameter": None, "score": 0.0},
                "replayed": {"parameter": None, "score": 0.0},
                "replaceable": {"parameter": None, "score": 0.0},
            },
        }
        return updated, [[None, 0.0], [None, 0.0], [None, 0.0]]

    model.set_loss_dict_bayesian = MethodType(refresh_only, model)
    return model

