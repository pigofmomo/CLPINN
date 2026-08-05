# Reproducibility notes

## Formal protocol

- Formal random seeds: `[0, 1, 2]`.
- Numerical precision: FP32 for the revised experiments.
- Optimization: Adam followed by L-BFGS unless a controlled ablation states
  otherwise.
- New runs must use a new output directory and must not overwrite an existing
  run.
- Failed, non-finite, and resource-limited runs must be retained and identified
  separately from successful runs.

## Method boundaries

- `ACR2-arch` is the ParamFNN architecture result used in the main six-method
  comparison.
- Parameter-branch Adam decay and L-BFGS freezing are independent controls and
  should not be inferred solely from the method name.
- `ACR2-finetune` is an optional downstream single-parameter adaptation stage.
- Sparse replay is the fixed-capacity comparison; full replay is an
  additional-capacity reference and should not be treated as resource matched.
- P2INN and HyperPINN results produced by this repository are controlled
  mechanism adaptations unless explicitly identified as an official upstream
  reproduction.

## Entry points

- Minimal safe runner: `cl_pinn.runner`.
- Five-case reproduction driver: `cl_pinn.experiments.reproduce_legacy`.
- Reviewer ablations: `cl_pinn.experiments.reviewer_ablations`.
- External comparisons: `external_baselines/implementations/`.

Run `python -m pytest -q cl_pinn/tests` before launching an experiment. Long
paper-scale runs require the reference data described in `docs/DATA.md` and
should be executed only after reviewing the case-specific configuration.

## Included evidence

Only compact aggregate tables are included under `results/`. The complete raw
run tree is omitted because it contains tens of gigabytes of checkpoints,
training arrays, search traces, and intermediate diagnostics. Aggregate tables
must not be used to reconstruct unavailable per-seed quantities or to replace
raw evidence in a formal audit.
