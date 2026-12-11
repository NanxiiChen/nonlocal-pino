# Ice melting local finite-difference reference comparison

## Goal and acceptance

Solve the local driven Allen–Cahn problem on the unit cube for held-out
ellipsoids from the current Melting bank. Quantify its difference from the
saved direct nonlocal solution at common points and five saved times. Verify
FD spatial and temporal sensitivity, inspect the remaining ice, and use the
archived case 005 FEM solution as an independent cross-check.

## Status

Complete. All 64 held-out ellipsoids ran at 128³ nodes, and cases 005, 008
and 012 completed both spatial and temporal refinement. Reloaded reference
and FD arrays passed independent coordinate, initial-condition and metric
checks. The same-grid cubic replay reproduced native sampled fields to the
declared floating-point tolerance and reproduced the saved positive fractions.
A discrete cosine eigenmode check gave spatial refinement ratios 3.9859 and
3.9965. The trapezoid-weighted diffusion sum was below 2e-13 on a random field.
There is no blocker or pending run.

## Results

The five-frame phase relative L2 pools squared errors and reference values
before dividing, with an equal weight per ellipsoid in the cohort mean.
The 64-case mean is 0.1425% on the 24³ native diagnostic nodes and 0.3230%
on the 128² central slice. The final-time means are 0.1291% and 0.3771%.
At 5 s the largest ice fraction gap on the common 128³ grid is 0.01435
percentage points (case 012). FD retains positive phase nodes in 36 cases
and native retains them in 38. Cases 031 and 038 have tiny native remnants
of 0.000715% and 0.000334% of the cube.

| Refined case | FD vs direct, five frames, 24³ | FD vs direct, five frames, slice | Spatial change at fixed step, 24³ | Step halving on 255³, full grid |
| --- | ---: | ---: | ---: | ---: |
| 005 | 0.15639% | 0.37743% | 0.00410% | 0.00030% |
| 008 | 0.10180% | 0.25522% | 0.00248% | 0.00018% |
| 012 | 0.19373% | 0.40800% | 0.00505% | 0.00039% |

In case 005 the archived FEM norm gives 0.01062% for FD and 0.14745% for
direct on the 24³ volume sample. The corresponding slice numbers are
0.02230% and 0.35748%. Changing only the outer-wall closure at the
local diffusion weight yields a pooled full-grid L2 of at most
3.18e-6% across the three controls. Using the local weight with the graph
closure reproduces essentially the entire FD versus direct difference.
Initial-field generation plus 128³ FD integration takes a median 8.90 s
per case under the concurrent 4–5-core CPU affinity configuration.

[Per-case metrics and provenance](../../../artifacts/melting_fd_reference_results.json).

## Changes and verification

Added the standalone `examples/icemelting3d/fd_reference.py` entry
point and the example README section. The result JSON records the
64 paired phase norms and ice fractions, three refinements, graph
controls, the archived FEM comparison and timing scope. Python module
syntax, reload checks, the figure, and `git diff --check` passed.

## Formulation and reproduction

The local run fixes the saved nondimensional coefficients and
Euclidean ellipsoid SDF at the declared 128³ or nested 255³ grid nodes.
At the left wall the reflected ghost equals the first interior value,
giving the normal contribution \(2(\phi_1-\phi_0)/h^2\).
The right wall follows the same reflection. Edge replication instead
gives one inward neighbor difference in the direct graph. The current
horizon is shorter than the face-diagonal distance, so interior rows
differ only by the coefficient on the six-neighbor difference sum.
The ratio of native to local interior diffusion is 0.6858547757362532.
See the [centered Neumann ghost derivation](https://web.math.ucsb.edu/~grigoryan/124B/lecs/lec17.pdf#page=2).

The three refinement IDs were chosen to include the existing FEM pair
(005), a completely melted small ellipsoid (008), and the largest
terminal ice fraction in the native bank (012). Initial and saved output
coordinates and times match exactly. The rest of the cohort uses the
128-node baseline. Positive-node fractions compare on identical grids.
The archived case 005 FEM trajectory has the historical practical acceptance,
with its original strict slice time-refinement gate unpassed.

From the repository root, use a fresh output directory for each command.

```bash
source .venv/bin/activate
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1
melting_fd_bank=/root/autodl-tmp/data/icemelting3d/operator_ellipsoids_test64_20261114_v1
melting_fd_fem=/root/autodl-tmp/data/icemelting3d/operator_local_fem_v1/case005-imex-n96-dt0p00125.npz

python -m examples.icemelting3d.fd_reference --bank "$melting_fd_bank" \
  --output reports/melting-fd-all128 --nodes 128 --dt .0125 --cases $(seq 2 65)

python -m examples.icemelting3d.fd_reference --bank "$melting_fd_bank" \
  --output reports/melting-fd-controls128 --nodes 128 --dt .025 --time-refine \
  --cases 5 8 12 --graph-controls --fem-case005 "$melting_fd_fem"

python -m examples.icemelting3d.fd_reference --bank "$melting_fd_bank" \
  --output reports/melting-fd-matched128 --nodes 128 --dt .00625 --cases 5 8 12

python -m examples.icemelting3d.fd_reference --bank "$melting_fd_bank" \
  --output reports/melting-fd-refined255 --nodes 255 --dt .0125 --time-refine \
  --cases 5 8 12 --base-fd reports/melting-fd-matched128 --fem-case005 "$melting_fd_fem"
```

Per-case `.npz` files contain sampled FD fields, matched coordinates, the
initial ellipsoid metadata and full-grid ice fractions. `--save-full`
also writes the five uncompressed full-grid fields. The completed run and
verified case 005 PNG/PDF are in `reports/melting-fd-reference-20261211/`.
