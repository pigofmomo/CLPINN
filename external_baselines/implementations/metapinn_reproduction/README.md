# Penwarden Meta-PINN minimal reproduction

This project reproduces the model-aware weight-initialization idea from:

> Michael Penwarden et al., *A Metalearning Approach for Physics-Informed
> Neural Networks (PINNs): Application to Parameterized PDEs*, JCP 477 (2023).

The first implemented benchmark is the one-dimensional viscous Burgers
equation

```text
u_t + u u_x = nu u_xx,  x in [-1, 1], t in [0, 1]
u(x, 0) = -sin(pi x),   u(-1, t) = u(1, t) = 0
nu in [0.005, 0.05].
```

## What is reproduced

The paper's model-aware method is not Reptile or MAML. It trains a PINN at the
center of the parameter interval, uses that checkpoint to initialize PINNs at
several support viscosities, then interpolates the aligned trained weight
vectors as a function of viscosity. For an unseen viscosity, the interpolated
weights provide the PINN initialization.

This repository compares three initializations under the same adaptation
budget:

- `random`: Xavier initialization;
- `center`: the fully trained center-viscosity checkpoint;
- `spline`: a natural cubic spline fitted independently to every aligned PINN
  weight coordinate.

It reports relative L2 error against a Cole-Hopf/heat-equation spectral
reference, physics loss, training time, and the complete adaptation curves.

## Run

The smoke run takes a deliberately tiny budget and only checks the complete
pipeline:

```bash
cd external_baselines/implementations/metapinn_reproduction
python run_burgers.py --smoke
```

A paper-shaped small experiment (still much cheaper than the publication) is:

```bash
python run_burgers.py \
  --output-dir ../../results/new_runs/burgers_small \
  --support-count 8 \
  --center-adam-steps 2000 --center-lbfgs-steps 300 \
  --support-adam-steps 1000 --support-lbfgs-steps 200 \
  --adapt-adam-steps 500 --adapt-lbfgs-steps 100
```

Run tests with:

```bash
python -m unittest discover -s tests -v
```

## Deliberate differences from the paper

- The published Burgers experiment used 16 support PINNs, a 5-by-5 tanh MLP,
  100 initial/boundary points, 10,000 collocation points, 500 Adam adaptation
  steps, then L-BFGS. The CLI defaults retain the 5-by-5 network but use a
  smaller sampling/training budget so a first run is practical.
- The paper surveys spline, RBF, polynomial, GP/LMC, multitask, MAML, and center
  initializations. This minimal reproduction starts with the most direct
  baselines and cubic spline interpolation.
- Support tasks must share the center checkpoint. Training every support PINN
  from an unrelated Xavier draw breaks neuron alignment and makes direct
  coordinate-wise weight interpolation ill-defined.
- No external solution data enters the PINN loss. Reference solutions are used
  only for evaluation.

## Outputs

Each run writes:

- `config.json`: complete experiment configuration;
- `support.npz`: viscosities and aligned trained weight vectors;
- `center.pt`: center checkpoint;
- `summary.csv`: final metrics for every method/test viscosity;
- `curves.csv`: adaptation loss/error versus optimizer step;
- `run_summary.json`: aggregate metrics and artifact locations.

The code is intentionally framework-light so the training/evaluation protocol
can later be wrapped around the same PDE builders used by a DeepXDE CL-PINN.

## PINN_cl common Burgers protocol

`run_common_burgers_param.py` is an isolated zero-shot architecture harness.
Unlike the older scripts, it exactly follows PINN_cl's parameter convention
`p in [0.01, 1]`, physical viscosity `nu=p/pi`, and evaluates the same 100
parameter values on PINN_cl's saved 100-by-200 numerical reference grids.

The default methods remain the original reduced pilot pair:

```bash
python run_common_burgers_param.py \
  --output-dir ../../results/new_runs/common_example --device cuda
```

Additional comparators are opt-in:

- `p2inn_paper`: the official phase-1 encoder shape adapted from three equation
  parameters to this single Burgers parameter;
- `hyperpinn`: a physics-informed hypernetwork that generates all weights and
  biases of a coordinate-only target PINN.

The original independent uniform HyperPINN screen used seven hidden layers of
width eight in both networks. A later audit of official DATS commit
`af2b641b416e5899f40cc42493c8df0b9f9f1c61` showed that this is not the
official DATS architecture, so those runs are retained only as explicitly
independent architecture screens:

```bash
python run_common_burgers_param.py \
  --output-dir ../../results/new_runs/hyperpinn_2k --device cuda --seed 0 --steps 2000 \
  --methods hyperpinn
```

A capacity-matched screen uses target width 14 (`12,301` parameters versus
`13,001` for concat) while leaving the seven layers and hypernetwork width
unchanged:

```bash
python run_common_burgers_param.py \
  --output-dir ../../results/new_runs/hyperpinn_capacity_matched --device cuda --seed 0 \
  --steps 2000 --methods hyperpinn --hyper-target-width 14
```

The opt-in official-architecture adaptation instead uses the DATS Burgers
target with seven Linear layers (six width-eight hidden layers), the
`1-64-32-16-16-393` ReLU hypernetwork, Xavier-uniform weights, `0.05` biases,
and physical-viscosity input scaling `10*nu`:

```bash
python run_common_dats_official.py \
  --output-dir ../../results/new_runs/dats_official_hyperpinn_2k --device cuda --seed 0 \
  --steps 2000
```

These are independent common-protocol adaptations. They are not executions of
the P2INN, HyperPINN, or DATS authors' official benchmark code. In particular,
the HyperPINN harness uses uniform continuous task sampling and does not
implement DATS's adaptive task sampler. Valid conclusions and stopped/invalid
screens are recorded in PINN_cl's
`docs/project/实验与复现规范.md`.

## Cached GPT-PINN common-protocol adaptation

`run_common_gpt_pinn.py` is an opt-in, reduced-budget GPT-PINN mechanism
adaptation. It trains nine frozen 4-by-20 basis PINNs on `p in [0.01,1]`,
precomputes their values and derivatives on a fixed collocation batch, and
fits only the outer coefficients for candidate selection and test tasks. It
does not reproduce the official 60,000-step basis budget.

The nominal fixed coefficient step from the official long-budget setup was
non-finite on this reduced-budget run. The invalid artifacts are retained.
`evaluate_common_gpt_bases.py` reuses exactly the same checkpoints to report
nearest-two interpolation and a deterministic Armijo-stabilized diagnostic;
neither output should be labelled an official GPT-PINN benchmark. The plain
Reptile pilot in this repository likewise does not implement all NRPINN
supervised/unsupervised/semi-supervised variants.
