# Data

Large reference datasets are intentionally excluded from this lightweight
repository.

Place local data under the following project-relative layout:

```text
data/
  cases/
    burgers/
    allen_cahn/
    poisson/
  reference_truth/
```

The source code resolves these paths through `cl_pinn.paths`; no absolute
server paths or symbolic links are required.

## Benchmark sources

| Case | Reference solution used by the code | Regeneration status |
|---|---|---|
| Schaffer-like | Analytic expression evaluated at runtime | Fully self-contained |
| Burgers | FP64 arrays generated with MATLAB `pdepe` | Solver source is under `cl_pinn/experiments/solver_sources/` |
| Allen--Cahn | FP64 arrays generated with MATLAB `pdepe` | Solver source is under `cl_pinn/experiments/solver_sources/` |
| Kovasznay | Analytic velocity and pressure fields | Fully self-contained |
| Linearized Poisson--Boltzmann | COMSOL LiveLink for MATLAB output | Requires the external COMSOL model/function used by the authors |

`cl_pinn/experiments/param_pde/gen_data.py` and the solver-source directory
document the available generation entry points. Do not overwrite an existing
reference dataset when regenerating data; write to a new directory and verify
the grid, boundary conditions, shape, and precision first.

The Poisson generator has an external COMSOL dependency that is not included in
this repository. This limitation should be considered when claiming complete
from-scratch reproduction.
