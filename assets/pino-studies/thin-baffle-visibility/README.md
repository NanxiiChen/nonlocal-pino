# Direct diffusion around an insulating baffle

Figure v1 compares right-chamber mass for an open and a sealed tip. Each
nonlocal trajectory is a direct integration. The independent fitted local
FEM is evaluated at the same 51 times. The trained networks use the open
geometry. [PINN comparison](https://github.com/NanxiiChen/nonlocal-pino#trained-pinn-comparison).

![Right-side tracer inventories on open and sealed geometries with a detail of actual tip bonds.](thin-baffle-visibility.png)

[Editable PDF](thin-baffle-visibility.pdf) · [Per-time mass and path exchange](mass_exchange.csv) ·
[Four endpoints](endpoints.csv) · [FEM reference curves](reference.csv) ·
[Arrival brackets](arrivals.csv) · [Time refinement](time_refinement.csv) · [File checksums](SHA256SUMS).

## What crosses the wall?

All entries below are signed net transfers at time 0.025 as percentages of
the total initial tracer mass, 0.0882. The initial right-side mass is zero.

| Tip | Visibility | Via opening | Through solid | Right mass | Local FEM | Curve RMSE (percentage points) |
|---|---|---:|---:|---:|---:|---:|
| Open | On | 0.5956 | 0 | 0.5956 | 0.7494 | 0.0676 |
| Open | Off | 0.2847 | 13.4708 | 13.7555 | 0.7494 | 8.8004 |
| Sealed | On | 0 | 0 | 0 | 0 | 0 |
| Sealed | Off | 0 | 13.7555 | 13.7555 | 0 | 9.0756 |

With filtering, the open-tip endpoint falls 0.1538 percentage points below
FEM (20.5% of the FEM endpoint). Closing the tip eliminates all cross-cut
bonds and the sealed right chamber stays empty throughout. The open and sealed
unfiltered graphs have identical concentration histories because the seal
changes only bond visibility. In the sealed geometry every cross-cut exchange
passes through solid. These observations measure discrete exchange and compartment mass.

Arrival is the first upward crossing of 0.10% of initial mass. On the 51 saved
times, interpolated opening-path arrivals are 0.016178 with visibility off
and 0.012756 with it on. The open FEM inventory crosses at 0.011519. The
filtered opening thus carries more tracer and reaches the threshold earlier.
With visibility off, the *total* inventory already crosses in the first
output interval, [0, 0.0005]. Independent integration on finer time steps
locates that early crossing at 0.0000552. The arrival CSV also gives the
bracketing times and the 0.01% and 0.50% threshold results.

## Geometry and numerical checks

The fluid occupies a 1 by 0.60 box around a rectangular baffle
\([0.49,0.51]\times[0,0.48]\). The closed FEM duplicates the 25 shared
vertex unknowns along \(x=0.5\) between heights 0.48 and 0.60, imposing
natural zero flux on each trace. The graph closes the same zero-width slit.
Both geometries use the same 5,904 cell centres, each of area 0.0001, and
508,950 undirected radius candidates. The spacing is 0.01, the horizon is
0.08 and diffusivity is 1. Full-stencil calibration sets both diagonal
second moments to 2. The solver retains the original initial concentration,
quadratic kernel and regional outer-wall truncation. [Configuration](config.json) ·
[FEM provenance and refinement](reference_provenance.json).

Disabling visibility restores 7,646 bonds in the open geometry, including
7,596 across the chamber midpoint. Their respective total exchange
conductances are 4.68367 and 4.63172. The closed geometry restores 10,806
bonds, including 10,756 across the midpoint (7.96614 and 7.91419).
Conductance is the particle volume times the off-diagonal generator
coefficient. The original open tip retains 3,160 cross-cut bonds with
filtering enabled. [Counts, weights, connected components and timings](graph_stats.json).

Each retained bond crossing \(x=0.5\) contributes its conductance times
\(c_{\rm left}-c_{\rm right}\) to one path. A single matrix exponential
propagates the concentration and both cumulative exchanges. Across all 204
saved records their sum reproduces the right inventory change within
\(5.4\times 10^{-14}\) percentage points. The maximum relative global mass drift
is below \(8\times 10^{-15}\). Curve RMSE uses trapezoidal time integration of
the squared difference from FEM, divided by the time window before taking
the square root. The four direct integrations, including assembly and field
output, took 6.37 s in the recorded CPU run.

An independent Heun replay halves its step from 0.0000625 to 0.00003125.
The largest change in right inventory over the 51 outputs is 0.000232
percentage points with visibility off and below 0.000001 with it on.
Independent FEM mesh and time refinement changed the open inventory by at
most 0.00803 and 0.00000252 percentage points, respectively. The archived
open-visible concentrations agree with the new matrix-exponential solution to within
\(5.45\times10^{-15}\) at all nodes and times. [Audit record](audit.json).

## Reproduce from the repository root

The recorded environment was Python 3.12.3, NumPy 2.4.6, SciPy 1.17.1 and
Matplotlib 3.11.0. Use the project interpreter and an installed, embeddable
Helvetica regular TTF for the paper figure. The independent FEM inputs are
the archived [open/closed replay](inputs/fem-opening.json) and
[three-level refinement](inputs/fem.json). They suffice to reproduce the
reference export. The optional final check uses the original nodal field on
the study server.

```bash
study=assets/pino-studies/thin-baffle-visibility
out=reports/thin-baffle-visibility-replay
py=.venv/bin/python
font=/root/.local/share/fonts/pino/Helvetica.ttf
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

"$py" "$study/export_reference.py" --opening-record "$study/inputs/fem-opening.json" \
  --refinement-record "$study/inputs/fem.json" \
  --published-curves assets/pino-studies/thin-baffle-wall-treatment.csv --output "$out"
"$py" "$study/solve.py" --output "$out"
"$py" "$study/summarize.py" --output "$out" --reference "$out/reference.csv"
"$py" "$study/audit.py" --output "$out" --archived-fem "$study/inputs/fem-opening.json"
"$py" "$study/plot.py" --data "$out" --font "$font"
```

The output directory includes the candidate graph, all four nodal field
histories and the five CSV tables for the analysis and figure. The following
command also checks the historical nodal field on the study server.

```bash
"$py" "$study/audit.py" --output "$out" --archived-fem "$study/inputs/fem-opening.json" \
  --archived-fields reports/thin-baffle-spatial/direct/h010-d080.npz
```
