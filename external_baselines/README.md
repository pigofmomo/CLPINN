# External baseline implementations

This directory contains controlled implementations used to compare CL-PINN
with P2INN, HyperPINN, and Meta-PINN mechanisms.

```text
implementations/
  metapinn_reproduction/   Meta-PINN and related Burgers experiments
  paper_fidelity/          Original-task and structure-fidelity checks
  parametric_fairness/     Shared four-PDE comparison protocol
```

Raw checkpoints, logs, official repository snapshots, and large result trees
are excluded from this lightweight release. The code distinguishes official
reproduction, independent reproduction, and mechanism adaptation; these labels
should not be merged when reporting results.

Each implementation has its own entry points and configuration. The shared
protocol uses the same PDE definitions, unseen target parameters, online step
budgets, and evaluation metrics where the original method permits a direct
comparison. Method-specific advantages such as P2INN's compact SVD adaptation,
HyperPINN's generated target network, and Meta-PINN's initialization strategy
remain explicit rather than being removed for a single ranking.
