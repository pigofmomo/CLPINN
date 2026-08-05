from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, RBFInterpolator


class WeightSpline:
    """Coordinate-wise natural cubic spline over aligned PINN weight vectors.

    Penwarden et al. use SciPy's spline implementation, whose default behavior
    extrapolates beyond the outermost LHS supports.  The paper evaluates across
    the full parameter interval, so retaining that behavior is necessary near
    the two interval boundaries.
    """

    def __init__(self, parameters: np.ndarray, weight_vectors: np.ndarray):
        parameters = np.asarray(parameters, dtype=np.float64).reshape(-1)
        weight_vectors = np.asarray(weight_vectors, dtype=np.float64)
        if weight_vectors.ndim != 2 or weight_vectors.shape[0] != parameters.size:
            raise ValueError("weight_vectors must have shape [tasks, weights]")
        if parameters.size < 2:
            raise ValueError("at least two support tasks are required")
        order = np.argsort(parameters)
        self.parameters = parameters[order]
        self.weight_vectors = weight_vectors[order]
        if np.any(np.diff(self.parameters) <= 0):
            raise ValueError("support parameters must be unique")
        self._spline = CubicSpline(
            self.parameters,
            self.weight_vectors,
            axis=0,
            bc_type="natural",
            extrapolate=True,
        )

    def __call__(self, parameter: float) -> np.ndarray:
        value = float(parameter)
        return np.asarray(self._spline(value), dtype=np.float64)


class WeightRBF:
    """Multi-dimensional RBF surrogate over aligned PINN weight vectors.

    Penwarden et al. include radial-basis surrogates for multi-parameter
    Meta-PINNs.  Parameter coordinates are normalized to the unit box before
    fitting so dimensions with different physical units have comparable
    distances.  The surrogate predicts every flattened network weight at once.
    """

    def __init__(
        self,
        parameters: np.ndarray,
        weight_vectors: np.ndarray,
        *,
        lower: np.ndarray | None = None,
        upper: np.ndarray | None = None,
        kernel: str = "thin_plate_spline",
        smoothing: float = 1e-10,
    ) -> None:
        parameters = np.asarray(parameters, dtype=np.float64)
        weight_vectors = np.asarray(weight_vectors, dtype=np.float64)
        if parameters.ndim != 2:
            raise ValueError("parameters must have shape [tasks, dimensions]")
        if weight_vectors.ndim != 2 or weight_vectors.shape[0] != len(parameters):
            raise ValueError("weight_vectors must have shape [tasks, weights]")
        if len(parameters) < parameters.shape[1] + 1:
            raise ValueError(
                "RBF surrogate needs at least dimensions + 1 support tasks"
            )
        if np.unique(parameters, axis=0).shape[0] != len(parameters):
            raise ValueError("support parameters must be unique")

        fitted_lower = np.min(parameters, axis=0) if lower is None else lower
        fitted_upper = np.max(parameters, axis=0) if upper is None else upper
        self.lower = np.asarray(fitted_lower, dtype=np.float64).reshape(-1)
        self.upper = np.asarray(fitted_upper, dtype=np.float64).reshape(-1)
        if self.lower.shape != (parameters.shape[1],):
            raise ValueError("lower/upper bounds must match parameter dimensions")
        if self.upper.shape != self.lower.shape or np.any(self.upper <= self.lower):
            raise ValueError("every RBF parameter dimension needs positive range")

        self.parameters = parameters
        self.weight_vectors = weight_vectors
        normalized = self._normalize(parameters)
        self._rbf = RBFInterpolator(
            normalized,
            weight_vectors,
            kernel=kernel,
            smoothing=float(smoothing),
            degree=1,
        )

    def _normalize(self, parameters: np.ndarray) -> np.ndarray:
        return (parameters - self.lower) / (self.upper - self.lower)

    def __call__(self, parameter: np.ndarray) -> np.ndarray:
        parameter = np.asarray(parameter, dtype=np.float64).reshape(1, -1)
        if parameter.shape[1] != self.lower.size:
            raise ValueError("parameter dimensionality does not match RBF surrogate")
        prediction = self._rbf(self._normalize(parameter))
        return np.asarray(prediction[0], dtype=np.float64)
