# A physics-informed neural network for diffusion in a battery particle, checked against an exact solution and PyBaMM

[![tests](https://github.com/anindya2710/battery-pinn-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/anindya2710/battery-pinn-benchmark/actions/workflows/tests.yml)

In a lithium-ion cell, the voltage depends on the lithium concentration at the surface of
each electrode particle, and that concentration is set by diffusion inside the particle.
This project trains a physics-informed neural network (PINN) to solve that diffusion
problem, and measures it against two references: the exact analytical solution and
PyBaMM, an established battery simulator. The aim is not to show that a PINN can solve
the problem; it is to find out how well, at what cost, and which of its design choices
decide the answer.

## Questions

1. Does PyBaMM's solution agree with the exact solution, and how fine a mesh does it need?
2. How close can a PINN get to the exact solution, and where does its error sit?
3. The first version of this network had two weaknesses: a penalty, rather than a
   guarantee, for the initial condition, and a `2/r` term that blows up at the centre of
   the particle. Which of the two corrections matter, alone and together?
4. What does the PINN cost compared with PyBaMM?

## Method

**Problem.** Lithium diffusing out of one spherical particle of the negative electrode
during a 1C discharge, with PyBaMM's `Marquis2019` parameter set, its default for the
single particle model (Marquis et al., *J. Electrochem. Soc.* 166, A3693, 2019):

```
dc/dt = D (1/r^2) d/dr (r^2 dc/dr)      0 < r < R
dc/dr = 0                               at r = 0     (symmetry)
-D dc/dr = N                            at r = R     (constant outward flux)
c = c_0                                 at t = 0
```

Scaling with `r' = r/R`, `t' = tD/R^2` and `c' = c/c_max` leaves three numbers: the
starting concentration `c_0/c_max`, the scaled surface gradient `beta = NR/(D c_max)`,
and the duration in diffusion times. The network sees time as `tau = t/t_end`, so both
of its inputs run from 0 to 1. All three numbers are read from PyBaMM rather than typed
in, and the code refuses to run if the diffusivity varies with concentration, the flux
varies with time or the discharge ends early, since neither the exact solution nor the
network allows for that.

**References.** Because the diffusivity is constant and the flux is constant, the problem
has an exact solution as a series (Crank, *The Mathematics of Diffusion*, 2nd ed.,
chapter 6), evaluated here with 400 terms. The tests check that it satisfies the
equation, both boundary conditions and the mass balance, so it does not rest on the
citation. PyBaMM (Sulzer et al., *J. Open Res. Softw.* 9, 14, 2021) solves the same
problem by finite volumes, at its default 20 cells in the particle and at 100.

**Network.** Two inputs (`tau`, `r`), five hidden layers of 32 tanh units, one output;
4,353 parameters. The loss is a weighted sum of mean squared errors: the diffusion
equation at 3,000 interior points drawn afresh at every step, the centre and surface
conditions at 500 points each, and, where it is a penalty, the initial condition at 500.
The weights are 100 for the equation, 10 for the surface and the initial condition and 1
for the centre, as in the first version, and are the same in every configuration.
Training is 8,000 steps of Adam at a learning rate of 0.001, in single precision. Every
100 steps the loss is measured on a fixed validation set, and the network with the lowest
validation loss is kept. L-BFGS, where used, starts from that network and runs 1,000
iterations on a fixed set of points, in double precision (see Pitfalls); the number of
iterations it actually takes is recorded with the results.

**Configurations.** The two corrections are tested alone and together with Adam only (A
to D). Then both the corrected version and the original are refined with L-BFGS (E and
F), so that the effect of the corrections can be told apart from the effect of the
optimizer. Everything else, including the loss weights, is the same in all six.

| | Initial condition | Diffusion equation | Refinement |
|---|---|---|---|
| A: as first written | penalty term | `c_t - T(c_rr + 2c_r/r)`, sampled on [0.001, 1] | none |
| B | exact: `c = c_0 + tau N(tau, r)` | as A | none |
| C | penalty term | multiplied by r: `r c_t - T(r c_rr + 2c_r)`, sampled on [0, 1] | none |
| D | exact | multiplied by r | none |
| E | exact | multiplied by r | 1,000 L-BFGS iterations |
| F | penalty term | as A | 1,000 L-BFGS iterations |

Writing `c = c_0 + tau N` makes the initial condition hold exactly, whatever the network
`N` outputs. Multiplying the equation by `r` gives the same equation without a term that
divides by `r`, so it can be sampled at the centre itself, where it reduces to the
symmetry condition. It also changes how the loss weighs the equation: the multiplied
residual is the divided one times `r`, so its square counts each point in proportion to
`r^2`, and the region near the centre, where the `2/r` term is large, counts for little.
Comparing A with C therefore tests the two effects together.

**Measures.** Each network is evaluated on a grid of 121 times by 101 radii against the
exact solution: relative L2 error over the whole grid, the largest error at the surface,
the largest error before and after the first tenth of the discharge, and the error in
the mass balance (the volume-averaged concentration must fall by exactly `3 beta` per
diffusion time). The surface error is also converted into the error it would cause in
the negative electrode's open-circuit potential, in millivolts, through PyBaMM's
graphite potential curve. PyBaMM is read at the same 121 times, and measured at its cell
centres, at its own surface value and, for the mass balance, with its cell volumes. The
first sampled time after the start is `t_end/120`, 30 s, so neither method is judged in
the first seconds after the current switches on. Each configuration is trained with
seeds 0, 1 and 2.

## Results

Every number here is in [`results/summary.md`](results/summary.md). PINN values are the
median of three seeds, with the range in brackets.

![Concentration profiles and surface concentration, exact against PINN](results/figures/profiles.png)

### 1. PyBaMM agrees with the exact solution

| PyBaMM radial cells | relative L2 error | largest error inside | largest error at the surface | surface potential error |
|---:|---:|---:|---:|---:|
| 20 | 1.4e-04 | 1.3e-04 | 5.6e-04 | 0.036 mV |
| 100 | 8.8e-06 | 2.7e-05 | 2.5e-05 | 0.0014 mV |

Inside the particle PyBaMM is within 1.3e-04 of the exact solution at its default 20
cells. At that mesh its error is largest at the surface, which it extrapolates from the
cells, but even there it amounts to 0.036 mV in the electrode potential, and its cells
conserve lithium to rounding error (8.4e-15). Either mesh is a trustworthy reference; the
exact solution is better still, and the PINN is judged against it.

### 2. With Adam alone, the 2/r term was the fault, not the initial condition

| configuration | relative L2 error | largest surface error | largest error, first tenth | largest error, rest | surface potential error (mV) | training (s) |
|---|---:|---:|---:|---:|---:|---:|
| A: as first written | 5.7e-01 (5.4e-01–5.7e-01) | 5.9e-01 (5.6e-01–6.0e-01) | 7.7e-02 (7.4e-02–7.7e-02) | 5.9e-01 (5.6e-01–6.0e-01) | 81.61 (80.79–81.72) | 109 |
| B: exact initial condition only | 5.6e-01 (5.6e-01–5.7e-01) | 5.7e-01 (5.6e-01–5.8e-01) | 8.0e-02 (8.0e-02–8.1e-02) | 5.7e-01 (5.6e-01–5.8e-01) | 81.08 (80.85–81.25) | 97 |
| C: multiplied residual only | 9.7e-03 (8.5e-03–1.2e-02) | 3.8e-02 (3.7e-02–3.8e-02) | 3.8e-02 (3.7e-02–3.8e-02) | 9.4e-03 (8.2e-03–9.5e-03) | 1.76 (1.70–3.39) | 103 |
| D: both corrections | 3.3e-02 (3.0e-02–3.8e-02) | 2.6e-02 (2.6e-02–3.1e-02) | 2.6e-02 (2.6e-02–3.1e-02) | 2.0e-02 (1.8e-02–2.3e-02) | 10.78 (9.46–12.91) | 100 |
| E: D, then L-BFGS | 3.4e-03 (1.7e-03–4.2e-03) | 4.8e-03 (3.5e-03–5.0e-03) | 4.8e-03 (3.5e-03–5.0e-03) | 2.3e-03 (2.1e-03–3.3e-03) | 1.28 (0.59–1.47) | 125 |
| F: A, then L-BFGS | 9.6e-03 (9.3e-03–1.2e-02) | 4.0e-02 (4.0e-02–4.0e-02) | 4.0e-02 (4.0e-02–4.0e-02) | 1.0e-02 (9.9e-03–1.0e-02) | 2.10 (1.95–3.15) | 145 |

One would expect the exact initial condition to be the larger improvement, since a wrong
starting profile is the first version's most visible failure. However, B is no better than
A: both have an overall error above 50%, and by the end of the discharge their surface
potential is off by about 80 mV. Removing the `2/r` term (C) is what makes Adam work,
cutting the error by a factor of about 60. Multiplying by `r` also lowers the weight of
the points near the centre (see Configurations), so this result does not separate the
singular term from where the loss puts its weight.

### 3. With Adam alone, the two corrections together were worse than one

D, which has both corrections, has an overall error of 3.3e-02 against C's 9.7e-03. The
exact initial condition does lower the error early in the discharge, but training converges
more slowly: D's best network came at or within 100 steps of the end of its 8,000 Adam
steps in every seed, so it was still improving when it stopped. This is a comparison at
equal effort, not at convergence.

### 4. The optimizer matters as much as the formulation

Refining D with L-BFGS (E) cuts its error by a factor of about 10, to 3.4e-03 (0.34%),
with a surface error of at most 5.0e-03, or 1.47 mV in potential. The same refinement
rescues the first version as well (F), from about 57% to 0.96%, level with C, which
suggests that much of what looked like a broken formulation was an optimizer stuck on a
plateau. However, F keeps the penalty's error at the start of the discharge (4.0e-02),
which only the exact initial condition removes: E is better than F by a factor of about 8
there and about 3 overall. Both took the full 1,000 L-BFGS iterations in every seed, and
in two of F's three seeds its best network came at the last check, so F too was still
improving.

![Surface error over time for each configuration](results/figures/surface_error.png)

### 5. The remaining error sits at the surface, early in the discharge

Switching on the flux at t = 0 over a uniform profile creates a thin layer under the
surface where the concentration changes fastest. In every configuration that trains (C to
F), and in every seed, the largest error is in the first tenth of the discharge, between
1.3 times (D) and 4 times (C and F) the largest error over the rest of it. In A and B the
error instead grows steadily through the discharge. For D and E this is also where the
exact initial condition is weakest (see Pitfalls).

### 6. Accurate, but not competitive with PyBaMM for this problem

E's overall error is about 25 times PyBaMM's at its default mesh, and its surface error
about 9 times. Training took about 2.1 minutes, against 0.08 s for PyBaMM to build and
solve the whole cell model at either mesh, more than a thousand times longer. Once
trained, the network evaluates the full grid in 2 ms, but any change of parameters means
training again. Training times are wall-clock times on two CPU cores and vary by up to
about 20% between identical runs: E repeats D's Adam stage exactly, and F repeats A's,
and the end of [`results/summary.md`](results/summary.md) gives how long each took.

![Validation loss during training](results/figures/training.png)

The loss values in this figure are comparable within a formulation but not across them,
because the terms differ; the errors in the tables are comparable.

## What this does not show

- **That PINNs are not worth using for batteries.** This is the simplest case there is:
  one particle, constant diffusivity and constant current, where a mature finite volume
  solver is fast and accurate.
- **That a surrogate across currents would help.** The problem is linear, so the solution
  at any current is the same unit response scaled by `beta` (`c = c_0 - beta u`). A
  network trained across currents would be learning a multiplication.
- **Where a PINN might earn its place.** An inverse problem, such as estimating the
  diffusivity from measured surface data, or a diffusivity that depends on concentration,
  where no exact solution exists. Neither is tested here.
- **Other settings.** The results are for one network size, one set of loss weights,
  8,000 Adam steps and 1,000 L-BFGS iterations. Other choices would move the numbers, and
  D and F were still improving.

## Pitfalls

- **Units.** Scaled constants typed in by hand can look plausible and still describe an
  impossible battery. By the mass balance the average concentration falls by `3 beta` per
  diffusion time, so check that it stays between 0 and 1 over the run. Here every
  constant is read from PyBaMM and scaled in one place, `problem.py`.
- **PyBaMM's array shapes.** In current PyBaMM, `solution["r_n [m]"].entries` has shape
  (radius, position, time), so `r_n[j, 0]` is a row over time, not a radius, and writing it
  to a table fills each cell with an array. The radius is `r_n[:, 0, 0]`.
- **PyBaMM's output times.** Without `t_interp`, `sim.solve` returns the solver's own
  adaptive steps, over a thousand of them here, rather than the times you asked for.
- **PyBaMM's cells.** Its concentrations are cell averages at the cell centres, which stop
  short of the centre and the surface. Integrating them with Simpson's rule over the
  centres leaves out part of the volume and shows a 6% mass-balance error that is not
  there; weight each cell by its volume instead, and take the surface value from PyBaMM's
  surface concentration rather than from the last cell.
- **The centre of the sphere.** Adding a small number to `r` prevents a division by zero
  but not the problem: near the centre the `2/r` term multiplies the gradient by up to
  2,000, and the optimizer spends its effort there.
- **An inconsistent start.** A uniform profile at t = 0 and a non-zero gradient at the
  surface for t > 0 cannot both hold at the corner (t = 0, r = R). A penalty on the
  initial condition then competes with the surface condition. Building the initial
  condition into the output ends that competition but not the difficulty: the exact
  surface concentration at first falls like the square root of time, so in
  `c = c_0 + tau N` the network `N` would have to grow like `1/sqrt(tau)` at the surface
  as `tau` goes to 0, which it cannot do.
- **L-BFGS in single precision.** With the network in single precision, L-BFGS's line
  search for F stopped finding a lower loss after 207 to 242 of the 1,000 iterations asked
  for, and every later call returned without moving the weights; nothing reported it.
  Run it in double precision, and record the iterations it reports rather than the number
  requested.
- **Choosing the best network.** The training loss on freshly drawn points is too noisy to
  choose by. Measure a fixed validation set, and keep the best-so-far value outside the
  training loop.

## Usage

Python 3.12 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # for the exact versions behind results/, first:
                                    #   pip install -r requirements.txt
battery-pinn reference              # PyBaMM against the exact solution, a few seconds
battery-pinn benchmark              # every configuration and seed; about 35 minutes on 2 CPU cores,
                                    # and an interrupted run resumes where it stopped
battery-pinn benchmark --quick --seeds 0 --out /tmp/quick   # a quick check that it all runs
```

`battery-pinn benchmark` writes `results/summary.md`, `results/metrics.csv` (one row per
configuration and seed), `results/reference_check.csv`, `results/problem.json`, the
predictions and training histories of the first seed (`predictions_seed0.npz` and
`histories_seed0.json` with the default seeds), and the three figures. `battery-pinn summarize`
rebuilds the summary and figures from those files without training again. Every number
in this README comes from them. An interrupted benchmark reuses a finished run only if the
code and settings that produced it are unchanged.

## Repository layout

```
battery_pinn/
  problem.py     the physical problem and its scaled form
  analytic.py    the exact series solution
  reference.py   PyBaMM's single particle model, and the graphite potential curve
  model.py       the network, the two formulations, the residual and the loss terms
  train.py       Adam and L-BFGS training, validation, and the six configurations
  metrics.py     error measures, including the mass balance
  plots.py       the figures
  cli.py         the battery-pinn command (benchmark, reference, summarize)
tests/           pytest suite
results/         the output behind this README
CITATION.cff     how to cite this repository
```

## Tests

`python -m pytest` runs 45 tests in about 25 seconds on two CPU cores, with no warnings; the
first run after installing can take a minute or more while the libraries load. Among them:

- the residual is zero, to rounding, on `c = r^2 + 6 T tau`, an exact solution of the
  diffusion equation, for both formulations, and clearly non-zero on a function that
  breaks it;
- the series solution satisfies the surface and centre conditions, the mass balance and
  the diffusion equation itself, checked by finite differences;
- PyBaMM agrees with the series solution to within 0.001 everywhere, a finer mesh brings
  it closer, its cells conserve lithium, and its solution comes at the requested times;
- Simpson's rule over cell centres shows a false mass-balance error even for the exact
  solution, and weighting the cells by volume removes it;
- the default network has five hidden layers of 32 units and 4,353 parameters;
- the exact initial condition holds for a network with random weights;
- the divided form is unusable at the centre, and the multiplied form is finite there;
- the same seed gives the same network, and training returns the weights that scored
  the lowest validation loss, checked against a run stopped at that step, rather than the
  last ones;
- L-BFGS runs in double precision, on the same validation points as Adam, and the history
  records the iterations it actually took;
- each radius read from PyBaMM is a single number (PyBaMM returns the radius as an array
  over radius, position and time, and taking the wrong slice silently writes whole
  arrays into a table);
- a saved run is reused only by the same code and settings, and the saved runs are
  cleared at the end without deleting files the program did not write;
- `battery-pinn benchmark --quick` runs end to end and writes every output, named after
  the seed that was run.

The same suite and the quick benchmark run on every push through GitHub Actions, with the
latest dependencies on Python 3.12 and 3.13, and with the exact versions in
`requirements.txt`.

## Citing

See [`CITATION.cff`](CITATION.cff). If you use the PyBaMM reference, please also cite
PyBaMM (Sulzer et al., 2021).

## Licence

MIT. See [LICENSE](LICENSE).
