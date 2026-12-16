# Ice melting 3D — random-initial-condition PINO

## PINO overview

Learn the entire melting trajectory of a randomly shifted, rotated ellipsoid
from its initial phase volume. The outer cube and physical parameters are fixed;
only the initial ice shape varies. Training uses the PDE and prescribed initial
data, with no positive-time solution labels.

### Problem setup

The driven Allen–Cahn model is

$$
\phi_t=M\left(\Delta\phi-\frac{\phi^3-\phi}{\epsilon^2}\right)
-\lambda\frac{1-\phi^2}{\sqrt{2}\epsilon},
\qquad \phi\approx+1\text{ in ice},\quad\phi\approx-1\text{ in water}.
$$

The dimensional cube is \([-50,50]^3\), mapped to \([0,1]^3\), and the horizon
is5 s, or \(t^*\in[0,1]\). Normalized semiaxes are independently uniform in
[0.24, 0.36], center coordinates in[0.45, 0.55], with Haar-random rotations.
The initial diffuse interface uses the **Euclidean signed distance** to each
ellipsoid, positive inside. The training graph has no exchange outside the cube. The local FD
reference applies homogeneous Neumann data with mirrored ghost points.
The linear shrinking-sphere formula is only an approximate comparison profile,
not the reference for these random ellipsoids.

![Melting setup: ice-blue initial ellipsoid surrounded by water in the fixed cube](../../assets/pino-setups/icemelting3d.png)

Only initial center, semiaxes and orientation vary. The schematic shows one
prescribed initial shape; shading distinguishes ice and water, not temperature.
[Editable setup PDF](../../assets/pino-setups/icemelting3d.pdf) ·
[Source/style specification](../../artifacts/melting_setup_materials.json) ·
[Regeneration](../../assets/pino-setups/README.md).

### Important strategies

| Component | Selected operator recipe |
|---|---|
| Condition / encoder | One 32x32x32 initial phase volume; 4x4x4 patches -> 512 tokens; width 48, 2 blocks, 4 heads |
| Decoder | Coordinate cross-attention, then 3 temporal FiLM layers; spatial work shared across times; time JVP |
| Initial condition | Exact hard lift \(u_\theta=u_0+t^*N_\theta\), \(\phi_\theta=\tanh u_\theta\); \(u_0=d_E/(\sqrt2\epsilon^*)\) |
| Residual | Jacobian-scaled latent PDE residual, evaluated with the stable graph formulation; no separate IC loss |
| Spatial work |128^3 native graph, horizon 0.01; 256 cores plus their full halo, 32 initial sets and background rolling replacement |
| Online sampling |16 fresh initial ellipsoids/update; 8 shared random times |
| Optimizer | Adam, lr 1e-3, 10,000 updates; ordinary FP32/highest; no causal/interface weighting |

The raw query receives coordinates/time. The initial volume enters the encoder;
the known analytic initial function also supplies the hard output lift. No
future ellipsoid shape or melting speed is prescribed by that lift. The tanh
residual transform is a loss/preconditioning choice, distinct from simply
bounding the physical output.

### Representative results

Selected final checkpoint at **10,000 cold-start updates**, using the rolling
spatial pool:
`/root/autodl-tmp/tf-logs/icemelting3d/melting-pools-cold10k-20261111-01-rolling_pool/model_final.eqx`.

On the full 64-ellipsoid gallery cohort, the mean relative phase error is **0.2244% over all five times** and **0.2837% at 5 s** against the independent local FD solver. [All 64 scores and reproduction](../../artifacts/overview_phase_cohorts64.json).

| Historical fixed/rolling comparison on 8 reference shapes | Pooled five times | At 5 s |
|---|---:|---:|
| Phase relative L2, 24^3 diagnostic nodes | **0.1002%** | **0.1711%** |
| Solid-indicator relative L2, same nodes |0.2908%|8.4058%|

This historical comparison used time-refined direct nonlocal solutions on
the 128³ graph. Its phase errors use 24³ diagnostic volume queries.
The paired fixed-pool 10,000-step run gives 0.1203% pooled and 0.1132%
terminal phase error. Both modes use identical cold model/Adam state,
initial ellipsoids and time draws. At the five saved evaluations from
9,000 to 10,000 updates, pooled medians are 0.1203% fixed and 0.1439%
rolling. The user-selected default uses rolling; the measured rankings
vary with time, metric and endpoint. This is one runtime seed on eight
reused reference inputs. [Full cold10k comparison](../../docs/tasks/archive/melting-pools-cold10k.md).

The earlier fixed-pool 5,000-step Adam model was separately checked on one
ellipsoid against local FEM, giving 0.1479% pooled phase error, with a
0.1474% native/local reference difference on the same nodes. That
historical reference check and its SOAP control are recorded below.

### Three-dimensional interfaces and phase slices

![Ice retreat in the best, middle and worst ellipsoids, with a 3D surface and an XY slice at each of five times](../../assets/pino-main/icemelting3d.png)

The featured continuous-JVP model at 10k updates uses the established 64-shape
test bank. Sample groups are **Best / Middle / Worst**, inputs **57 / 19 / 56**,
ranked by equal-point, phase-only relative L2 over all five times and all original
3D volume queries. Middle is the lower central actual sample, not a mean field.
Each sample occupies one row. The five columns track melting from 0 to 5 s
at normalized times \(t^*=0,0.25,0.5,0.75,1\). Within each time column, the predicted
\(\phi=0\) ice surface is on the left and the XY slice at \(z^*=64/127\) is on the right.
Dark dashed slice contours show the **local FD** interface.
All 3D frames use identical orthographic camera, lighting and physical scales.
The ice-blue surface shading is separate from the shared RdBu slice color scale.

Panel errors are instantaneous phase relative L2 on the original24^3volume
queries, while surfaces use128^3dense predictions and slices128^2queries.
The first-frame dotted plane identifies the slice; no surface smoothing or
prescribed shrink law is applied. Inputs 57 and 19 have no positive-phase ice
surface in the last frame, labelled `Melted`.
[Editable 170 mm PDF](../../assets/pino-main/icemelting3d.pdf) ·
[Ranked FD scores and checkpoint](../../artifacts/pino_best_nonlocal_table_main.json) ·
[Publication record](../../artifacts/pino_main_figures.json).

The terminal fields, solid fractions and per-sample errors use the same 10,000-step continuous-JVP weights as the main figure.

![Ice volume fractions and PINO minus FD discrepancies for all 64 test ellipsoids](../../assets/pino-case-coverage/icemelting3d-solid-fraction.png)

Ice volume fraction counts nodes with positive phase on the same 128³ cube
for PINO and FD. Thin lines show all 64 trajectories. The right panel gives
PINO minus FD in percentage points. At 5 s, 47 PINO predictions and 36 FD
solutions retain ice. FD ice fills 6.68–16.55% of the cube initially and
0–0.310% at 5 s. The 24³ diagnostic grid misses 10 of the 36 FD remnants.
[Editable PDF](../../assets/pino-case-coverage/icemelting3d-solid-fraction.pdf) ·
[All 320 observations (CSV)](../../assets/pino-case-coverage/icemelting3d-solid-fraction.csv).

![Terminal PINO phase fields with local FD interface contours for 24 ellipsoids](../../assets/pino-case-coverage/icemelting3d-terminal24.png)

Samples 1–24 are evenly spaced in test-ID order. The central XY slices at
5 s show the predicted phase, enlarged to the middle 40% of each axis.
Ten slices contain a dashed FD zero contour. In the FD solution, ice lies
outside the slice for Samples 5, 10, 15 and 23. The other ten cases without
a contour have melted completely. Panel errors use the full 24³ volume at 5 s.
[Editable PDF](../../assets/pino-case-coverage/icemelting3d-terminal24.pdf) ·
[Sample IDs, FD ice states and errors (CSV)](../../assets/pino-case-coverage/icemelting3d-terminal24.csv).

[FD phase errors by sample (PDF)](../../assets/pino-case-coverage/icemelting3d-phase-errors.pdf) ·
[64 per-sample values (CSV)](../../assets/pino-case-coverage/icemelting3d-phase-errors.csv) ·
[Cross-case phase-error distributions (PDF)](../../assets/pino-studies/spatial-method-phase-errors/phase-error-violins.pdf).

The [historical fixed5k 3D gallery](../../assets/pino/icemelting3d.png) remains
available; it is not the model shown above.

### Time-derivative comparison

The archived study compares continuous-time JVP against five uniform BDF2
training grids. The final checkpoint scores below use the local FD reference.

The completed comparison uses final 10k weights and one paired seed 42. For each
of the 64 test ellipsoids, compute the physical phase relative L2 over all
13,824 volume queries at the five saved times 0/0.25/0.5/0.75/1, then average
samples. The independent local FD fields supply the phase reference.

| Time derivative | Phase mean ± sample SD | Complete cold time (s) |
|---|---:|---:|
| JVP | 0.1066% ± 0.0247% | 780.9 |
| BDF2, 25 intervals | 0.5270% ± 0.0938% | 818.5 |
| BDF2, 50 intervals | 0.1970% ± 0.0257% | 795.0 |
| BDF2, 100 intervals | 0.1455% ± 0.0317% | 800.2 |
| BDF2, 150 intervals | 0.3235% ± 0.0410% | 854.3 |
| BDF2, 200 intervals | 0.1489% ± 0.0272% | 768.4 |

![Melting time-derivative accuracy and complete cold cost](../../assets/pino-time-derivatives/icemelting3d_time_derivatives_fd.png)

The graph uses raw error ratios and one sample standard deviation across the
64 test cases. The horizontal JVP control has no assigned FD grid.
[Editable 170 mm PDF](../../assets/pino-time-derivatives/icemelting3d_time_derivatives_fd.pdf).

All runs use the same RTX 4080 SUPER/driver 595.71.05, ordinary FP32/highest,
autotune 0 and disabled CUDA command capture. Full parent clocks measure process
launch through exit, including imports/setup, compilation, all updates, 41
monitoring rounds on the full test set plus the final test round, output writes
and teardown. The separate resource probe, offline references and independent
post-training audits are excluded and recorded separately. Final physical
prediction reloads have zero field difference; hard initial fields and every
consumed non-time input match the contemporary JVP control.

In this paired trial, continuous JVP gives the lowest pooled FD error.
BDF2-100 gives the lowest 5 s error. Increasing the BDF2 interval count
produces mixed outcomes across this set of checkpoints.
Complete cold costs are close. Warm updates are 28.9 ms for JVP versus
32.6–33.7 ms for FD; differences in evaluation and output overhead also enter
the total clocks. Active peaks are about 1.50 versus 1.70 GiB.

[FD figure data](../../artifacts/melting_fd_ablation_figures.json) ·
[Original timings and checkpoint provenance](../../artifacts/melting_time_derivative_results.json) ·
[Published time-derivative study](https://nanxiichen.github.io/nonlocal-pino/ice-melting.html#time-derivative-comparison) ·
[Figure reproduction](../../assets/pino-time-derivatives/README.md).

### Full time grids at each optimizer update

At 10,000 updates on one RTX 4090, continuous JVP used eight fresh time
samples per update. BDF2 used all positive endpoints of the 16-, 32-, 64-
and 128-interval grids. Each violin shows the five-frame relative phase
error against local FD on the same 64 ellipsoids. The BDF2 line joins the
four measured training times. The horizontal line marks JVP at 6.15 min.

![Ice melting phase error distributions and measured full-grid BDF2 training times with a horizontal JVP reference](../../assets/pino-time-derivatives/icemelting3d_full_grid_time.png)

[Editable PDF](../../assets/pino-time-derivatives/icemelting3d_full_grid_time.pdf) ·
[Per-case figure data and measured times](../../artifacts/melting_full_grid_time_figure.json).

### Run and reproduce

```bash
source .venv/bin/activate
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_operator.py
```

This preset evaluates the two original monitor ellipsoids and 64 tests in
`/root/autodl-tmp/data/icemelting3d/operator_ellipsoids_fd_test64_20261211_v1`.
The reference uses the local seven-point Laplacian with a homogeneous
Neumann boundary and float64 RK4 at dimensionless step 0.0125.
[FD validation and comparison](../../docs/tasks/archive/melting-fd-reference.md).
No-argument `train.py` retains the separate single-sphere SOAP PINN default.
[Operator validation](../../docs/tasks/archive/icemelting-random-operator.md),
[local-FEM check](../../docs/tasks/archive/melting-operator-local-fem.md),
[figure sources and regeneration](../../artifacts/pino_readme_figures.json).

<details>
<summary>Detailed formulation, single-problem PINN defaults and historical controls</summary>

A shrinking ice sphere driven by an Allen-Cahn equation with a curvature-independent
source term. The linear-radius tanh profile below is an approximate comparison:
the three-dimensional Laplacian adds a curvature term, so this profile is not an
exact spherical solution. See the
[diagnosis](../../docs/tasks/archive/icemelting-late-time-diagnosis.md).

## SOTA default

Seed is run provenance, not a strategy parameter. `get_config()` omits
`train.seed`; `train.py --seed=2026` sets it for one run. The common untuned
default is42. Resolved saved configs retain it for replay/old model loading.

The canonical entry is [train.py](train.py), with
[configs/train_base.py](configs/train_base.py):
`python -m examples.icemelting3d.train` (or `python examples/icemelting3d/train.py`).
The numerical strategy matches the selected5 s/5000-update SOAP result
(the recorded run used seed42):
IC-only latent residual, exact prescribed IC, initial lr1e-3,
128^3 sparse cubic grid,delta0.01,K_core2000,K_pool200,Nt64,
4-layer64-unit tanh MLP,64-dimensional spatial/temporal embeddings at scales2/1.
SOAP uses beta1/beta2=0.9/0.99, refresh5, gradient clip100 and continuous
0.95-per1000 learning-rate decay to a1e-5 floor; matmul precision is `highest`.
Causal/interface weighting is disabled. Detailed options and error definitions
follow below.

Selected checkpoint:
`/root/autodl-tmp/tf-logs/icemelting3d/20261026-defaultcheck-ordinary-float32-seed42/ckpt_005000.eqx`.
This new explicit ordinary-FP32 cold start completes5000 updates; its full-grid
terminal phi relative L2 against the same-graph numerical reference is
**3.9052947454328864e-5** (independent CPU3.90581606e-5). Solid-fraction relative
L2 is3.54455e-4; predicted/reference solid-volume node fractions both equal
0.00407791. Late4000–5000 sampled graph phi median is3.48832e-5, with
range2.89452e-5–6.54558e-5. See the
[completed default validation](../../docs/tasks/archive/ordinary-policy-defaults.md). The direct reference is
`/root/nonlocal-pinn/reports/icemelting-weak-prior-20261024/reference.npz`;
pass it with `--config.eval.graph_reference_path=...` to enable graph-L2
monitoring. This optional monitoring does not change training.
SOTA here means the selected verified5 s graph-error result, distinct from
error against the approximate analytic profile and the historical4 s run
whose directory retains a `sota` tag. The earlier seed42 run
`20261024-5s-soap-lr1e3-seed42` had full-grid L2=6.10970e-5; it originally declared
20000 updates and stopped at5000. The new validation and default both declare5000. See the
[selected-default record](../../docs/tasks/archive/icemelting-default-preset.md).

### Independent seed check —2026-10-26

With the same IC-only latent/SOAP strategy at5 s/5000 updates, the new
predeclared `--seed=2026` gives **full-grid terminal graph phi L2=5.98573384e-5**,
compared with6.10970108e-5 for the recorded seed42 run. Independent CPU replay
gives5.98538783e-5; the reference and predicted solid-volume node fractions
both equal0.00407791. Solid-fraction relative L2 is5.43177e-4, distinct from
whole-cube phase L2. Last1000-update sampled graph phi median is4.97345e-5,
range2.73270e-5–5.92417e-5; full-grid late monitoring has only two snapshots,
4000/5000. This supports initialization stability in these two runs, not a
statistical guarantee. Sparse time keys, graph-pool and evaluation randomness
remain fixed. See the [validation](../../docs/tasks/archive/phasefield-seed-stability.md)
and [curves](../../docs/tasks/archive/phasefield-seed-stability-results-convergence.png).

### GPU compilation policy and speed

`train.py` now explicitly applies `train.gpu_policy="ordinary"` before backend
initialization. It retains unrelated `XLA_FLAGS` and rejects an inherited
`--xla_gpu_deterministic_ops=true` conflict. Use
`--config.train.gpu_policy=deterministic` to run a deterministic control.
The default arithmetic stays FP32. Earlier versions inherited external flags;
historical run records do not establish every shell's policy.

The [paired GPU audit](../../docs/tasks/archive/phasefield-gpu-policy-audit.md)
uses the complete128^3 sparse grid,2000 core points,200 pool entries,Nt64,
ic_latent residual and production SOAP step. Complete synchronized updates cost
26.62ms ordinary versus468.26ms with `--xla_gpu_deterministic_ops=true`, a17.6x
slowdown. Each mode runs125 updates (50 warm-up/75 measured), with identical
initial parameters, complete pool and time samples. These are steady updates
including sampling/optimizer, excluding first compile/evaluation/logging/saves.

The isolated latent diffusion uses11929 padded edges. Current deterministic
HLO introduces one11929-iteration loop in forward and three in its input-gradient
computation; ordinary retains scatter. Independent FP64 NumPy edge/transpose
formulas agree with both policies at better than3e-7 relative in the measured
controls. Optimizing only forward would miss substantial backward overhead.

For an explicit ordinary-policy run in a shell that previously set the flag:

```bash
XLA_FLAGS='' python -m examples.icemelting3d.train
```

No formulation, default sampling or optimizer was changed. The full ordinary5000-update replay above confirms low graph error. The short
paired benchmark alone does not establish equal long-run accuracy/reproducibility
across policies; FP64 melting was not part of this FP32 comparison.

## Current strategy

The production entry point is [train.py](train.py), with defaults in
[configs/train_base.py](configs/train_base.py). It combines an exact initial
condition in a tanh latent representation with the exactly transformed PDE
residual. Subsequent motion is learned from the PDE.

| Component | Current strategy |
| --- | --- |
| Default formulation | `phase.formulation="ic_latent"` |
| Initial condition | Embed the prescribed tanh profile through \(u_\theta=u_0+t^*N_\theta\), \(\phi_\theta=\tanh u_\theta\) |
| Future evolution | Learned correction; the trial function contains no prescribed speed or evolved radius |
| Loss | MAE of the transformed residual over valid core points and sampled times |
| IC handling | No IC sampling, IC MSE or IC GradNorm in hard-IC modes; PDE/IC weights are 1/0 |
| Spatial discretisation | Sparse cubic graph, \(128^3\) nodes, \(\delta=0.01\), six axial neighbours |
| Sampling | Precomputed fixed-shape core/halo subgraph pool; fresh uniform time samples each update |
| Network | Fourier-embedded MLP, four hidden layers of 64 units with tanh activations |
| Optimizer / runtime | SOAP, FP32 `matmul_precision="highest"`; `train.gpu_policy="ordinary"` |
| Additional weighting | Interface weighting zero; causal weighting disabled by default |
| Training data | PDE and prescribed IC; reference fields are evaluation-only |
| Time convention | Physical 0–5 s mapped to \(t^*\in[0,1]\) |
| Monitoring | Separate analytic/graph errors and pooled/terminal phase-field relative L2 |
| Loading | Explicit config/checkpoint/reference paths, without file-hash requirements |

The canonical default is the selected SOAP configuration from the
[five-second optimizer comparison](../../docs/tasks/archive/icemelting-soap-adam-5s.md):
5000 updates, initial learning rate 0.001, 2000 spatial core points and
64 time samples per update. Run `python -m examples.icemelting3d.train` to start
this configuration. The [artifact index](../../artifacts/index.yaml) records its
selected checkpoint under `default_training`; the older `sota` directory tag
belongs to the historical 4 s bounded run.

## Random initial ellipsoid neural operator (experimental)

The opt-in [configs/train_operator.py](configs/train_operator.py) is the current
recommended NO preset: online B16, Adam1e-3/10000updates, ordinary FP32/highest,
hard IC, latent PDE loss and a background rolling core/halo pool. Its numerical
configuration matches the selected cold10k checkpoint; runtime seed, run name
and research checkpoint cadence are recorded separately. The current 64-input evaluation uses independent local FD. Historical
eight-input experiments use the native nonlocal bank. The local-FEM check below evaluates
the historical fixed-pool 5,000-step model. SOAP remains available explicitly.
Generated figures/arrays are local artifacts, with a
[restoration manifest](../../README.md#artifacts-and-recovery).

This preset uses the same
physical Allen-Cahn melting equation,5s horizon,128-cube cubic graph, exact IC
and transformed residual. It does not change the single-sphere PINN default.
The encoder receives an initial3Dphase volume; queries contain XYZ and time,
with `local_dim=0`. The known initial function enters the physical hard-IC
wrapper, not the raw decoder query features:

$$
u_\theta(x,t^*;\phi_0)=\frac{d_E(x)}{\sqrt{2}\epsilon^*}
+t^*N_\theta(\operatorname{Encoder}(\phi_0),x,t^*),
\qquad \phi_\theta=\tanh u_\theta.
$$

Here \(d_E\) is positive inside the prescribed ellipsoid. Subsequent geometry
is unconstrained; no future ellipsoid, contraction speed or analytic trajectory
is built into this expression. Online training draws fresh independent
semiaxes uniformly in[0.24,0.36], center coordinates in[0.45,0.55], and a Haar
rotation from a normalized Gaussian quaternion. These bounds guarantee strict
containment in the unit cube. Dimensional semiaxes are24..36 and center
coordinates are-5..5 in the original physical cube[-50,50]^3. This is an ellipsoid-family
pilot, not arbitrary-topology training.

[ellipsoids.py](ellipsoids.py) computes Euclidean signed distance through the
nearest-surface Lagrange multiplier root, including center/axis/equal-semiaxis
cases. It uses a surface-constraint identity near a singular smallest-axis
projection rather than dividing tiny coordinates by an unresolved tiny root.
It is not a scaled radial level-set value. Sphere identities, rotated/interior
cases against constrained SciPy minimization, and FP32-versus-FP64 distances
are independently checked. See [Eberly's nearest-point construction](https://www.geometrictools.com/Documentation/DistancePointEllipseEllipsoid.pdf).

|Component|Operator pilot|
|---|---|
|Condition volume|One physical initial phase channel,32x32x32, CZYX order|
|3Dpatch encoder|4x4x4patches,512tokens,width48,2blocks,4heads|
|Spatial conditioning|Coordinate cross-attention to input tokens; XYZ queries|
|Temporal work|Shared spatial preparation, then3-layer temporal FiLM decoder/time JVP|
|Batch/sampling|16fresh ellipsoids/update,8shared uniform times,256cores,32initial core/halo sets and a background rolling FIFO|
|Training|Adam1e-3,10000updates, ordinaryFP32/highest matmul|
|Physical output/loss|Exact prescribed IC, stable latent residual MAE only|
|Held-out bank|2monitor and8final-test ellipsoids; no future-field training labels|
|Reference|Independent full-cube RK4 with step halving; no sphere/octant symmetry|

The actual graph has2097152nodes and12484608directed edges, degree6; padded
training queries use1792fixed core+halo slots for the rolling pool. Neither attention nor
the training decoder materializes the full spatial grid across all times.
Reference evaluation encodes once per condition and queries in1024-point
chunks. The shared `ConditionalFieldOperator` also keeps historical2Dpatch
ordering, initial parameters and checkpoint shapes unchanged;3Dwidth is
divisible by6 for three-axis sine/cosine token positions.
For scale, explicitly storing a B16/four-head attention matrix between all
128-cube queries and512tokens would alone require256GiB in FP32, before
backward or decoder activations. Core/halo sampling and chunked inference are
therefore part of this implementation, not an assumption that full-grid
batched attention fits on the48GiB card.

Eight-update GPU probes on the48GiB RTX3090 measure the full residual,
parameter gradient and Adam update:

|Batch|JAX peak active allocation|JAX memory pool|Warm mean update|
|---|---:|---:|---:|
|8|0.63GiB|2GiB|14.8ms|
|16|1.33GiB|4GiB|21.8ms|

JAX active allocation excludes CUDA context/driver memory; pool size is reported
separately. These are short memory probes with7warm updates, not long-run speed
or accuracy benchmarks. First-update compile+call takes111/113s; setup~10..11s.

The canonical FD bank can be rebuilt from the frozen native cohort manifest and
matched validation record. The FD solver computes each physical trajectory
independently. Use a fresh destination when preparing a second copy.

```bash
source .venv/bin/activate
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1
melting_cohort=/root/autodl-tmp/data/icemelting3d/operator_ellipsoids_test64_20261114_v1
melting_fd_bank=/root/autodl-tmp/data/icemelting3d/operator_ellipsoids_fd_test64_20261211_v1

python -m examples.icemelting3d.fd_reference --bank "$melting_cohort" \
  --output reports/melting-fd-regenerated --nodes 128 --dt .0125 --cases $(seq 0 65)
python -m examples.icemelting3d.fd_bank --native-bank "$melting_cohort" \
  --fd-dirs reports/melting-fd-regenerated --output "$melting_fd_bank" \
  --qualification artifacts/melting_fd_reference_results.json --time-tolerance 1e-5
```

In a GPU shell, train on continuously sampled ellipsoids with the saved FD bank
used for evaluation.

```bash
source .venv/bin/activate
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 \
  python -m examples.icemelting3d.train \
  --config=examples/icemelting3d/configs/train_operator.py
```

Saved configs identify
the3Darchitecture/IC distribution; checkpoint loading uses
`operator_data.build_network(saved_config,key)` and direct file paths.
Training records actual ellipsoid parameters/time draws, source paths,
checkpoints, loss, allocator statistics, timings and held-out predictions.

Reference gates concern time integration at the declared native graph, not
local-PDE spatial convergence. Report phiL2 together with solid-indicator L2,
interface absolute error and solid fraction: mostly-water full-domain phiL2
can conceal lost small particles. A relative solid metric is explicitly null
if the reference norm is exactly zero; it uses no artificial denominator floor.

First cold start:5000Adam updates/B16,80000distinct online ellipsoids, full
process300.57s (5.01min), trainer257.17s. The first update includes108.24s of
compilation/call; subsequent synchronized updates average22.43ms and online
geometry sampling3.41ms. Full-run JAXpeak active1.332GiB/pool4GiB. All10native
128-cube references pass time refinement (maximum1.422e-7); future fields never
enter training. The two monitor shapes are separate from the eight final-test
shapes. Final checkpoint only, no test-based selection.

|Eight held-out shapes, mean physical errors|Pooled times|At5s|
|---|---:|---:|
|phi relative L2 on24-cube diagnostic nodes|0.2266%|0.0922%|
|Solid-indicator relative L2 on same nodes|0.6425%|4.5017%|
|phi relative L2 on128x128central z slice|0.4201%|0.2861%|

Mean terminal solid-fraction relative error is1.2133% (maximum3.3453%); mean
absolute error is1.227e-5 of cube volume on diagnostic nodes. Interface-band
physical phiRMSE averages0.01088 for \(|\phi_{ref}|<0.9\). Small late particles
remain less accurate: maximum terminal solid-field L2 is10.594%. The stationary
IC baseline has45.62% pooled phiL2 on the same test bank. Reported3Dmodel errors
use24^3diagnostic nodes, not full128^3inference;128^3is the direct-reference
integration grid. High-resolution slices provide an additional field check.
One run/eight tests do not establish seed stability or arbitrary-shape accuracy.

Run/checkpoint:
`/root/autodl-tmp/tf-logs/icemelting3d/20261029-melting-operator-online-b16-01/model_final.eqx`.
Source/input-stream/metric audits pass; checkpoint replay max gap9.56e-7, and
the original2Dmodel/checkpoint behavior is retained. [Full task and verification](../../docs/tasks/archive/icemelting-random-operator.md),
[convergence](../../docs/tasks/archive/melting-operator-convergence.png),
[phase fields](../../docs/tasks/archive/melting-operator-fields.png),
[held-out3Dinitial shapes](../../docs/tasks/archive/melting-operator-initial-shapes.png).

The operator also accepts `--config.train.optimizer=soap` through the same
`train.py` entry. A matched cold start keeps5000updates/B16/lr1e-3, all79initial
arrays,80000actual online ellipsoids and40000time draws identical to Adam;
only optimizer and output run name change. SOAP uses the shared upstream
SOAP_JAX0.2.2 factory, beta1/beta2=.9/.99, refresh5, clip100 and no1D
preconditioning. No reference labels or test checkpoint selection are used.

|Eight held-out inputs, final5000 checkpoint|Adam|SOAP|
|---|---:|---:|
|Pooled phi relative L2|0.2266%|0.0785%|
|Terminal phi relative L2|0.0922%|0.1291%|
|Pooled solid-indicator relative L2|0.6425%|0.2235%|
|Terminal solid-indicator relative L2|4.5017%|6.5036%|
|Terminal solid-fraction relative error|1.2133%|4.0156%|
|Full cold process|300.57s|492.06s|
|Warm synchronized update, excludes sampling|22.43ms|33.66ms|

SOAP improves early/intermediate fields and pooled errors in this pair, while
late small-solid errors worsen. Time integration/reference and diagnostic-grid
scope are unchanged. Peakactive allocation is1.332/1.590GiB for Adam/SOAP,
both with4GiB JAXpools; first-update compile/call is108.24/247.12s. Keep the
Adam operator default; one pair does not establish optimizer stability or
universal superiority. Single-sphere SOAP defaults remain separate.
SOAP checkpoint:
`/root/autodl-tmp/tf-logs/icemelting3d/20261029-melting-operator-online-b16-soap-01/model_final.eqx`.
[Matched control and validation](../../docs/tasks/archive/melting-operator-soap.md),
[monitor convergence](../../docs/tasks/archive/melting-operator-soap-convergence.png).

## Dimensional Governing Equation

$$
\frac{\partial\phi}{\partial t} = M\left(\Delta\phi - \frac{F'(\phi)}{\epsilon^2}\right) - \lambda\frac{\sqrt{2F(\phi)}}{\epsilon}
$$

with \(F(\phi)=\frac14(1-\phi^2)^2\), using \(|\phi|\le1\) for the source expression:

$$
F'(\phi) = \phi^3 - \phi,\qquad \frac{\sqrt{2F(\phi)}}{\epsilon} = \frac{1 - \phi^2}{\sqrt{2}\,\epsilon}
$$

- **Domain**: \(\Omega = [-50, 50]^3\)
- **IC**: sphere of radius \(R_0 = 35\) at origin:

$$
\phi(\bm x, 0) = \tanh\!\left(\frac{R_0 - |\bm x|}{\sqrt{2}\,\epsilon}\right)
$$

- **Approximate comparison profile**:

$$
\phi(\bm x, t) = \tanh\!\left(\frac{R(t) - |\bm x|}{\sqrt{2}\,\epsilon}\right),\qquad R(t) = R_0 - \lambda t
$$

---

## Non-Dimensionalisation

Map to unit cube \([0,1]^3\) and \(t^* \in [0,1]\):

$$
\bm x^* = \frac{\bm x + 50}{L_c},\quad t^* = \frac{t}{T_c}
$$

with \(L_c=100\) and production \(T_c=5\,\mathrm{s}\). The sphere centre is
\(\bm x_c^*=(0.5,0.5,0.5)\). Production, FEM and research-pilot defaults now all
use physical5 s; saved historical runs retain their own recorded time scales.

Non-dimensional parameters:

$$
N_1 = \frac{M T_c}{L_c^2},\quad N_2 = \frac{N_1}{\epsilon^{*2}},\quad N_3 = \frac{\lambda^*}{\sqrt{2}\,\epsilon^*}
$$

where \(\epsilon^* = \epsilon / L_c\), \(\lambda^* = \lambda T_c / L_c\), \(R_0^* = R_0 / L_c\).

### Non-Dimensional Governing Equation

$$
\frac{\partial\phi}{\partial t^*} = N_1 \Delta^*\phi - N_2\,(\phi^3 - \phi) - N_3\,(1 - \phi^2)
$$

### Non-Dimensional Comparison Profile

$$
\phi(\bm x^*, t^*) = \tanh\!\left(\frac{R_0^* - \lambda^* t^* - |\bm x^* - \bm x_c^*|}{\sqrt{2}\,\epsilon^*}\right)
$$

with \(R^*(t^*) = R_0^* - \lambda^* t^*\).

---

## Nonlocal Formulation

Replace \(\Delta^*\) with the nonlocal operator \(D_\delta\) (\(D_\delta \approx -\Delta^*\)):

$$
\frac{\partial\phi}{\partial t^*} + N_1\,D_\delta\phi + N_2\,(\phi^3 - \phi) + N_3\,(1 - \phi^2) = 0
$$

PINN residual:

$$
r_\phi = \frac{\partial\phi}{\partial t^*} + N_1\,D_\delta\phi + N_2\,(\phi^3 - \phi) + N_3\,(1 - \phi^2)
$$

---

## Parameters

| Symbol | Value | Description |
|---|---|---|
| \(M\) | 0.1 | Mobility |
| \(\lambda\) | 5.0 | Interface speed (dimensional) |
| \(R_0\) | 35 | Initial sphere radius (dimensional) |
| \(L_c\) | 100 | Characteristic length |
| \(T_c\) | 5.0 s | Production characteristic time |
| Grid | \(128^3\) nodes | Production sampling grid, including faces |
| \(h^*\) | \(1/127\) | Production node spacing |
| \(\epsilon^*\) | 0.0225 | Fixed independently of the training grid |
| \(R_0^*\) | \(0.35\) | Non-dimensional initial radius |
| \(\lambda^*\) | \(0.25\) | Non-dimensional source parameter (\(\lambda T_c / L_c\)) |
| \(T^*\) | \(1.0\) | Non-dimensional total time |

---

## IC-only formulation and transformed residual

With \(d=\sqrt{2}\epsilon^*\), the latent trial function is

$$
u_\theta(x,t^*)=\frac{R_0^*-|x-x_c|}{d}+t^*N_\theta(x,t^*),
\qquad \phi_\theta=\tanh(u_\theta).
$$

It embeds the given initial condition exactly. No front speed, later radius,
Eikonal equation or evolved profile is prescribed. [phase.py](phase.py) initializes
the correction network's final layer to zero, giving a stationary untrained
field. The factor \(t^*\) fixes its initial value while allowing
\((u_\theta)_{t^*}(x,0)=N_\theta(x,0)\) to be learned. The source parameter enters
through \(N_3\) in the PDE. The transformed nonlocal residual is

$$
r_u=(u_i)_{t^*}+N_1\sum_jw_{ij}
\frac{\sinh(u_i-u_j)\cosh(u_i)}{\cosh(u_j)}-N_2\tanh(u_i)+N_3.
$$

For finite latent values, \(r_\phi=(1-\phi_i^2)r_u\). The code evaluates the
cosh ratio using log-domain arithmetic, preserving small bulk-phase changes
without dividing by a rounded zero. Minimizing \(|r_u|\) changes the training
objective while preserving the pointwise equation: its loss magnitude cannot
be compared directly with \(|r_\phi|\). Pilots use the same full-grid phase
residual, geometry and reference errors for evaluation. Their reference checks
time integration error at fixed spatial discretisation; they do not establish
convergence to the continuous local PDE.

Output tanh with the original residual still optimizes \((1-\phi^2)r_u\),
which suppresses latent errors in saturated phases. The transformed objective
removes that factor from the optimized residual. The graph has
\((D_\delta\phi)_i=\sum_jw_{ij}(\phi_i-\phi_j)\), with \(w_{ij}\ge0\) and zero
row sums. [losses.py](losses.py) evaluates the edge ratio using
`sinh(u_i-u_j) * exp(logaddexp(u_i,-u_i)-logaddexp(u_j,-u_j))`.
It uses neither a denominator floor nor residual clipping.

## Default production training and L2 monitoring

`configs/train_base.py` now defaults to `phase.formulation="ic_latent"`: the
IC-only trial function above and the stable transformed residual. The final
correction layer starts at zero (stationary IC); subsequent motion is learned.
Hard-IC modes optimize only the PDE MAE, with no redundant IC loss or IC GradNorm
weight. The selectable controls are:

| `phase.formulation` | Representation | Training objective |
| --- | --- | --- |
| `ic_latent` (default) | Exact IC with tanh latent field | MAE of \(r_u\) |
| `ic_phase` | Same exact IC and tanh field | MAE of \(r_\phi\) |
| `raw_phase` | Raw phase output | PDE MAE + soft-IC MSE, with GradNorm |

The separate legacy `arch.use_hard_constraint` flag is output-only tanh and must
remain false for both IC-only modes. Sparse nonlocal, finite differences and local AD are supported;
the local transformed diffusion is \(-\Delta u+2\tanh(u)|\nabla u|^2\).

For the default mode, the loss is

$$
\mathcal L=\frac{1}{K_{\rm core}N_t}
\sum_{i\in\mathrm{core}}\sum_{k=1}^{N_t}|(r_u)_i(t_k^*)|.
$$

Halo nodes supply neighbouring values; halo-only rows and padding do not enter
the average. `sample.N_ic` is used only in `raw_phase`. Reference fields, radius
targets and interface-width targets are absent from the training loss. The graph
retains only in-domain neighbours, with no separate BC loss.

### Training settings and sampling

The scalar correction MLP has four hidden layers of 64 units, with spatial and
temporal Fourier embedding dimensions 64, scales 2.0/1.0, and tanh hidden
activations. `arch.tensor_split=True` splits the first layer's spatial/time
matrix products without changing its mathematical function.

The training grid spacing is \(h^*=1/127\). The cubic horizon
\(\delta/h^*\approx1.27\) has six axial neighbours per interior node. The graph
and 200 uniformly padded subgraphs are precomputed, and updates cycle through
the pool. Each update draws new uniform times in \([0.001,1)\). Network fields
are evaluated on core plus halo nodes; valid PDE residuals are reduced over the
core mask, keeping shapes fixed under JIT. Finite differences (`nl.method="fd"`)
are an alternative;
`"local"` uses AD derivatives and resampled spatial LHS points. The supplied
nonlocal graph reference applies to `"sparse"` only.

| Setting | Base training | Bounded cold-start preset |
| --- | ---: | ---: |
| Config | `configs/train_base.py` | `configs/train_cold_start.py` |
| Physical horizon | 5 s | 5 s |
| Optimizer updates | 5000 | 2000 |
| Spatial core points | 2000 | 256 |
| Time samples per update | 64 | 16 |
| Initial learning rate | 0.001 | 0.001 |
| Subgraph pool entries | 200 | 200 |

Both use SOAP with \(\beta_1=0.9\), \(\beta_2=0.99\), precondition refresh
every 5 updates, and global gradient-norm clipping at 100. The learning rate
decays continuously exponentially by 0.95 per 1000 updates, with floor
\(10^{-5}\). `train.matmul_precision="highest"` is explicit. Interface
weighting (`loss.iface_gamma_*`) is zero and causal weighting
(`loss.use_causal`) is false by default.

`train.optimizer="adam"` selects Adam for an optimizer comparison. The current
factory uses its installed Optax defaults (\(\beta_1=0.9\), \(\beta_2=0.999\),
\(\epsilon=10^{-8}\)); SOAP uses the explicit settings above. Compare them with
the same initial model, samples, time horizon, learning rate/schedule and update
budget, and record both phase-field error and elapsed time. A shared-rate
comparison evaluates these configured choices rather than separately tuned
optima for each algorithm.
The [five-second optimizer comparison](../../docs/tasks/archive/icemelting-soap-adam-5s.md)
records the matched5000-update protocol, checkpoint selection, L2 histories,
runtime and interpretation of the approximate analytic reference.

### Commands and outputs

```bash
source .venv/bin/activate
python -m examples.icemelting3d.train
# Same defaults with Adam:
python -m examples.icemelting3d.train --config.train.optimizer=adam
# Default training with the same graph-reference L2 monitoring as the comparison:
python -m examples.icemelting3d.train --config.eval.graph_reference_path=reports/icemelting-weak-prior-20261024/reference.npz
# Restore original soft-IC formulation explicitly:
python -m examples.icemelting3d.train --config.phase.formulation=raw_phase
# Bounded production-entry-point cold start (2000 updates, K_core=256, Nt=16,
# lr=0.001) using the previously generated local graph reference:
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_cold_start.py
```

The bounded cold-start preset changes the listed training budget and batch sizes,
and enables the evaluation reference path. It uses the same default learning rate.
Its `eval.graph_reference_path` points to a local artifact produced by the pilot
reference command; choose a matching reference path for another checkout. It is
evaluation data only. An empty path explicitly disables graph-reference metrics.
The loader checks physical parameters, length scale, centre, graph, grid, shapes
and physical snapshot times; different stored time scales are matched in seconds,
without changing the governing parameters or interpolating reference fields.

Each run uses a fresh directory under the configured log root and refuses an
existing run directory. It saves config/source snapshots and a source file-path
list (`source/files.json`), initial weights, checkpoints, final weights,
`evaluation.json`, `metrics.jsonl`, and `summary.json`. The runtime `--seed` controls the
cold-start network and local sampler. Sparse-mode time keys, graph-pool and
evaluation seeds remain fixed; changing it mainly probes initialization.
Checkpoint filenames now count completed optimizer updates; `model_initial.eqx`
is update 0. Historical weights need their original raw builder, while new IC-only
weights need `_build_phase_network(config,key)` before leaf deserialization.
No existing checkpoint files or artifact locations are rewritten.

Artifact loading uses explicit file paths: reference arrays use
`np.load(config.eval.graph_reference_path)`, and checkpoints use
`eqx.tree_deserialise_leaves(checkpoint_path, model_template)`. New summaries
record `model_path="model_final.eqx"`, relative to the run directory. No expected
file hashes or checksum manifests are required, including for older checkpoints.
Historical reports may retain old checksum fields; loaders do not read them.

### Relative L2 definitions

For the physical final time \(T\), terminal spatial relative L2 is

$$
E_{\rm terminal}
=\frac{\sqrt{\sum_i[\phi_\theta(x_i,T)-\phi_{\rm ref}(x_i,T)]^2}}
{\sqrt{\sum_i\phi_{\rm ref}(x_i,T)^2}}.
$$

Pooled L2 applies the same norm over all five evaluation times together; it is
neither terminal-only error nor the average of per-time relative errors. These
are errors of \(\phi\) over the whole cube, including water, and differ from
solid-fraction, interface-only, radius or volume errors. Low residual alone does
not establish low L2, and late L2 need not decrease monotonically.

The graph reference is direct float64 RK4 integration of the same fixed spatial
graph, with a time-step-halving check. Its octant storage uses centred-sphere
symmetry to reconstruct the full cube. It evaluates PINN error at that spatial
discretisation. Analytic error includes the approximate profile's discrepancy;
the FEM solver is a separate local-PDE comparison. Changing the grid or horizon
changes the graph model and requires separate spatial validation.

TensorBoard and JSONL distinguish these phase-field relative L2 metrics:

| JSONL key (TensorBoard prefix `eval/`) | Meaning |
| --- | --- |
| `analytic_pooled_rel_l2` | One pooled norm over 8000 fixed grid nodes and five times, vs approximate analytic profile |
| `analytic_terminal_rel_l2` | Same nodes at the final time only, vs analytic |
| `graph_pooled_rel_l2`, `graph_terminal_rel_l2` | Corresponding metrics vs matching graph integration, when supplied |
| `analytic_terminal_full_rel_l2`, `graph_terminal_full_rel_l2` | Final-time spatial field over every grid node |

The 8000 evaluation nodes are selected once with seed 123. The five evaluation
times are \(t^*=0,0.25,0.5,0.75,1\). Full-grid inference uses fixed chunks of
32768 nodes by default.

`eval/rel_L2` retains the pooled analytic meaning. Full-grid terminal evaluation
runs at update 0, every `eval.full_grid_every` updates (default 1000), and the final
update; sampled metrics run every `log.eval_every` updates (default 200).
`eval.chunk_size` fixes inference batch shape, including padding on a short final
chunk. Nonfinite loss/gradients cause a visible failure instead of sanitization.
Analytic and numerical-reference errors remain distinct because the nominal
linear-radius profile is approximate, even for a perfectly trained graph solver.


## Reference generation and research controls

An isolated research pilot compares the raw phase field with a hard-initial-value
tanh latent representation and an exactly transformed nonlocal residual. It
keeps the default six-neighbour graph, recomputes its weights in float64 for the
direct reference, and never reads reference labels during training. The default
pilot embeds only the prescribed initial condition. Its untrained field is
stationary; velocity and later geometry must be learned from the PDE. This is
the validated basis for the production default described above.

```bash
# Independent CPU reference, then isolated GPU pilots; no historical resume.
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m examples.icemelting3d.accuracy reference
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m examples.icemelting3d.accuracy check
python -m examples.icemelting3d.accuracy train
```

The pilot configuration is `configs/accuracy_weak_prior.py`. Generated fields,
checkpoints and metrics go to its explicit, separate `reports/` directory.
Existing outputs are protected from overwrite; choose another output directory
in a copied configuration for a new run. `--config PATH` selects that file and
`--method ic_balanced` runs only the selected method.

The earlier `configs/accuracy_pilot.py` remains an explicit strong-prior control:
its `latent_*` methods also subtract the known forcing term \(N_3t^*\) from
the trial function. That builds in near-reference nominal front motion, so
their low errors cannot establish autonomous evolution learning. Use that
configuration explicitly only when studying the effect of this prior; the
default `ic_*` controls remove it.
See the [IC-only validation record](../../docs/tasks/archive/icemelting-weak-prior.md)
for matched-budget controls, reproducibility and limits of the accuracy claims.

## Spatial sampling controls

The canonical NO uses a rolling pool and 10,000 cold-start Adam updates.
It starts with 32 uniform 256-core sets, then a bounded background FIFO
supplies a new set each update. One CPU worker prepares up to 32 future
sets. Fixed buffers hold 1,792 nodes and 1,536 edges, preserving every
six-neighbor stencil. Initial profiles and physical time samples are also
redrawn each update. The selected recipe keeps the same five-second horizon.

Historical 5,000-step matched controls start through the same `train.py`:

```bash
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_operator_fixed_pool.py
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_operator_rolling_pool.py
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_operator_full.py
```

All preserve128^3nodes, the original physics/initial distribution, B16/Nt8,
hardIC/latent PDE, Adam and5000updates. Fixed and rolling use identical first32
uniform256core sets and strict1792node/1536edge padding. NumPy
`Generator(draw_id).choice(N,K,replace=False)` avoids the legacy full-grid
permutation; this is a new matched sampling stream, not a bitwise rerun of the
historical `RandomState` pool. A bounded background FIFO supplies one new set
per subsequent rolling update. Coordinates, complete six-neighbor halo and
edge/core masks change together; all times share the prepared spatial features.

Full mode evaluates the residual on all2097152nodes, using disjoint32768core
chunks with complete halos. It accumulates gradients weighted by core count
over the full grid before **one** optimizer update. This preserves the exact
discrete mean objective mathematically; FP32 summation/Adam trajectories can
differ from an unchunked implementation. Chunks bound activation memory but
do not remove the full-grid computation cost. Measure full memory/wall cost
before scheduling a long comparison. Existing native reference banks are
evaluation-only; no evolved training labels or extra Neumann loss are added.
Per-run sampling/initial+final optimizer states and synchronized spatial/
condition/update timers are recorded directly. The older canonical recipe
is available as `configs/train_operator_5k.py`.

For a fresh 10,000-update pool comparison, use the explicit cold preset:

```bash
python -m examples.icemelting3d.train \
  --config=examples/icemelting3d/configs/train_operator_pool_10k.py \
  --config.sample.spatial.mode=fixed_pool --seed=43
python -m examples.icemelting3d.train \
  --config=examples/icemelting3d/configs/train_operator_pool_10k.py \
  --config.sample.spatial.mode=rolling_pool --seed=43
```

Both calls initialize a fresh model and Adam state. The optional explicit
log.model_every=250 saves model snapshots at monitoring steps, enabling
same-trajectory midpoint and late-checkpoint diagnostics. Evaluation retains
the original fixed1024query chunks and eight reference ellipsoids.

The completed cold10kseed43pair on the same RTX4090 gives the following
means over the same8testellipsoids. The5000columns use checkpoints from
these new trajectories.

| Spatial mode | 5000 pooled / terminal phase L2 | 10000 pooled / terminal phase L2 | Warm effective median |
|---|---:|---:|---:|
| Fixed |0.2347% /0.1154%|0.1203% /0.1132%|16.26ms|
| Rolling |0.4132% /0.2264%|0.1002% /0.1711%|16.68ms|

Cold process times are263.1/267.4s and active peaks1.494GiB. Both actual
cold states and all condition/time draws match within the pair; the first5000
sampling draws also match the preceding seed43study. Their5000model metrics
differ from that independent run despite the same cold state and draws;
strict optimizer-trajectory repeatability under ordinaryFP32remains unresolved.

Late checkpoint tests at9000/9250/9500/9750/10000still fluctuate. The median
pooled phase error is0.1203%fixed/0.1439%rolling; the final pooled comparison
favors rolling on7of8inputs and terminal favors fixed on8of8. These outcomes
support an endpoint-sensitive comparison,without a stable population ranking.
[Cold10krecord](../../docs/tasks/archive/melting-pools-cold10k.md).

The2026-10-31 matched cold5000comparison uses the same80000actual ellipsoids,
40000time draws, initial model/Adam state and first32core sets. Final mean
errors on the original eight held-out native inputs are:

| Spatial sampling | Pooled phi L2 | Terminal phi L2 | Warm effective step | Cold process |
|---|---:|---:|---:|---:|
| Fixed pool |0.1631%|0.2218%|12.74ms|190.06s|
| Rolling pool |0.4217%|0.2514%|13.25ms|190.65s|

Warm effective time excludes the first100updates and includes synchronized
spatial retrieval/transfer, online initial-field construction and GPU update.
Cold wall includes imports/setup/JIT,5000updates, monitoring, final evaluation
and saves. Active GPU peaks are1.4952/1.4955GiB. Same safe padding is used in
both controls; historical tighter pool timing is a different implementation.
Rolling producer wait totals0.0236s, with2.0604s replacement transfer. Actual
unique PDE cores increase8174->958123 (0.3898%->45.6869%of the grid), but this
one pair does not show a whole-field accuracy benefit. Final rolling pooled
phi is2.59times fixed, though both are below0.5%; histories fluctuate in the
low-error range and do not establish a stable optimizer floor or ranking.
Solid-indicator pooled/final errors are0.4634%/9.9928%fixed and1.1899%/8.1180%
rolling, so whole-field phase and tiny late-solid rankings differ.

Physical L2 uses24^3diagnostic nodes at five times, averaged per input. References
integrate the full128^3native graph; these are not full-grid/continuum L2 or a
fresh blind/seed-stability claim. Convergence curves use two fixed monitoring
inputs, distinct from the eight final evaluation inputs. These are historical 5,000-step results.
The 2026-11-11 seed43 repeat also uses FP32 for both actual saved models,
Adam5000 and the identical eight test inputs. Its final pooled phase errors
are0.1290%fixed and0.5449%rolling,terminal0.2062%/0.5199%. These are final-model
comparisons. Late monitoring on two separate inputs fluctuates strongly:
seed43rolling is0.1115%at4750and0.4739%at5000; the4000–5000monitor median
is0.1498%rolling versus0.2012%fixed. In seed42the corresponding medians
are0.1089%rolling/0.0936%fixed. Thus a final-update preference does not establish
a lower converged error floor or worse rolling generalization. Both seed pairs
reuse the same spatial draw sequence and the same eight test ellipsoids.
Both recipes draw new initial conditions and times each update. The reference
uses FP64for both arms; training and actual saved neural parameters are FP32.
[Precision and endpoint audit](../../docs/tasks/archive/melting-pool-generalization-audit.md).

Full-grid training was canceled by the user after a3update performance probe
(15.44s warm step,38.31GiB activepeak); no full5000accuracy result is claimed.
Fresh standard1024query GPU checkpoint replay passes. A supplemental65536query
field-consistency check fails at0.00577absolute phi; its full-spatial residual
ranking is not used. The [open query-chunk issue](../../docs/issues/melting-query-chunk-consistency.md)
limits conclusions to the verified identical GPU/evaluation path. It is not
resolved by explicit/captured inputs, removing JVP or changing SDF batching.
Checkpoint/actual-stream/saved-field audit and plots are in the
[comparison record](../../docs/tasks/archive/melting-spatial-pool-comparison.md).

## Independent FEM comparison

The rewritten independent FEM solver reads physical coefficients and IC
metadata directly from the saved PINO config and held-out manifest declared
in [configs/solver_base.py](configs/solver_base.py). It fixes
\(\epsilon^*=0.0225\) independently of mesh size. It uses full-cube CG2
tetrahedral finite elements, consistent mass, degree8reaction quadrature,
IMEX BDF2 time integration and natural homogeneous Neumann conditions
on every face. The exact rotated/shifted ellipsoid SDF is shared as prescribed
initial data; no neural residual, nonlocal operator or future labels enter FEM.

Run one explicit mesh/time resolution in the separate environment:

```bash
conda activate fenicsenv
mpirun --allow-run-as-root -np 12 python examples/icemelting3d/solver.py \
  --config examples.icemelting3d.configs.solver_base \
  --index 5 --subdivisions 48 --dt 0.005 \
  --output /root/autodl-tmp/data/icemelting3d/operator_local_fem_v1/case005-n48-dt005.npz
```

Production and FEM defaults use \(T_c=5\,\mathrm{s}\) and \(t^*\in[0,1]\), so
their endpoint is physical time5 s. Match interface thickness and the saved
physical scales before comparing outputs. Changing \(T_c\) recomputes all
time-scaled coefficients; the normalized endpoint remains \(t^*=1\).

Every single-resolution output starts with `validated_reference=false`;
the aggregate refinement/acceptance record must accompany any reference claim. Available
adjacent mesh levels32/48/64/96 and dt.005/.0025/.00125/.000625 retain identical physics;
per-time phase/solid relative-L2 gates are5e-4/1e-2. These are explicit
validation choices, not a claim that an untested coarse output is converged.
Evaluate at the same physical points/times as both saved neural checkpoints,
and distinguish total local-FEM errors from fitting errors against the native
graph target. Their scalar error norms do not add in general. Run FEM MPI and
JAX GPU work in their separate environments without concurrency.

IMEX BDF2 treats local diffusion implicitly, extrapolates the weak reaction
load as \(2G(\phi^n)-G(\phi^{n-1})\), and uses BE/explicit-reaction startup.
It reuses constant consistent mass/stiffness matrices, without mass lumping
or nodal reaction collocation. Homogeneous-ODE step refinement verifies
second-order convergence. The explicit `time.scheme="implicit_midpoint"`
control retains a nonlinear fully implicit alternative. See
[Ascher, Ruuth and Wetton (1995)](https://doi.org/10.1137/0732037).
The N24 pilot was rejected for insufficient resolution (initial interpolation
already undershoots -1.005); its result is not a validated reference.

### Local versus nonlocal reference check (one held-out ellipsoid)

For randomly selected held-out input5, the matching N96 CG2 FEM (7,189,057
DOFs, dt*=0.00125) and existing full128-cube native nonlocal reference give:

| Dimensionless time | 3D diagnostic phi relative L2 | Central-slice phi relative L2 |
|---|---:|---:|
| 0.00 | 0.0070% | 0.0103% |
| 0.25 | 0.0930% | 0.1495% |
| 0.50 | 0.1754% | 0.3210% |
| 0.75 | 0.1993% | 0.4548% |
| 1.00 | 0.1670% | 0.5351% |
| Five-time pooled | **0.1474%** | **0.3575%** |

Errors use the local FEM norm at identical24^3diagnostic nodes and128^2slice
points, not continuous/full-grid L2. Spatial64->96 max phase difference is
0.0378%; time.0025->.00125 is0.0295% on3Dnodes and0.0737% on the slice.
The user accepts this accuracy and stops the conditional finer solve; the
original strict0.05% slice gate remains recorded as failed, with explicit
`status=accepted_by_user`, not relabeled as passed. Native time refinement
is much smaller (max1.176e-7 relative).

Continue using the native reference for routine monitoring of the current
whole-field phase objective; no operator optimization is required for that
purpose from this one-case check. Retain local checks when making finer
accuracy comparisons. Reference choice can change model ordering at this
small error scale: reloaded final Adam pooled phi is0.2383% against native,
0.1479% against FEM; SOAP is0.0709% against native,0.1861% against FEM.
These errors need not add: fitting and reference-gap fields can partly cancel.
The late small-solid metric remains in the detailed report but is not the
user's current optimization target. No training/default/checkpoint changes.

[Reference fields](../../docs/tasks/archive/melting-local-fem-reference-fields.png),
[all metrics](../../docs/tasks/archive/melting-local-fem-evaluation.json),
[refinement and error curves](../../docs/tasks/archive/melting-local-fem-refinement-errors.png),
[formulation, validation and accepted scope](../../docs/tasks/archive/melting-operator-local-fem.md).
Local artifact: `/root/autodl-tmp/data/icemelting3d/operator_local_fem_v1/case005-imex-n96-dt0p00125.npz`;
its acceptance record is linked in the task. Native artifact:
`/root/autodl-tmp/data/icemelting3d/operator_ellipsoids_v1/condition_005.npz`.
This is a single-input engineering validation, not uniform accuracy across
all ellipsoids or evidence for a local-AD speed comparison.

### Local finite-difference reference check

The Cartesian FD control uses the local Allen–Cahn equation and prescribed
ellipsoid above. A centered seven-point Laplacian with mirrored ghost values
enforces homogeneous Neumann data, and float64 RK4 advances the physical phase.
For the current direct nonlocal reference, the cubic horizon reaches only the
six axial neighbors. Its interior stencil has the same neighbor sum with a
weight of 11062.15, compared with 16129 for standard FD on the 128-node axis.
The ratio 0.68585 applies to the discrete diffusion term on an identical
input field. Both solvers use the same physical coefficients and reaction.

The five-frame 128³ FD comparison covers all 64 held-out ellipsoids. The
sample-mean pooled relative phase L2 is **0.1425%** on the native 24³
diagnostic points (range 0.0983–0.1982%) and **0.3230%** on the central 128²
slice. At 5 s, 36 FD cases and 38 direct cases have at least one positive
phase node. The largest absolute difference in terminal ice volume fraction
is 0.01435 percentage points on the common grid. The
[experiment record](../../docs/tasks/archive/melting-fd-reference.md)
gives the nested 255³ checks, archived case 005 FEM cross-check and reproduction
commands. [Per-case results](../../artifacts/melting_fd_reference_results.json).

The current rolling-pool 10k PINO has mean five-frame phase error of 0.0980%
against direct nonlocal and 0.2244% against FD on these 64 cases. The 5 s
means are 0.1588% and 0.2837%. The [paired PINO assessment](../../docs/tasks/archive/melting-pino-fd-evaluation.md)
uses the published volume predictions and verifies a fresh checkpoint replay.
[All 33 ablation checkpoints scored on both references](../../docs/tasks/archive/melting-ablation-fd-evaluation.md).

### Sampled FEM PINO versus nonlocal PINO

A matched cold-start 10,000-update pilot uses the same conditional network,
random ellipsoids, hard IC, tanh-transformed residual, Adam schedule and rolling
core/halo sampling. The explicit controls are
[nonlocal](configs/train_operator_compare_nonlocal.py) and
[FEM](configs/train_operator_compare_fem.py); the production preset is unchanged.
Both controls disable GPU kernel autotuning and use FP32, condition batch 16,
8 shared times and 256 core nodes on the same \(128^3\) grid.

The FEM training operator assembles six linear Kuhn tetrahedra per Cartesian
cell, with lumped mass \(M_L\), stiffness \(K\) and nodal reaction quadrature:

$$
M_L\dot\phi+N_1K\phi+
M_L\bigl[N_2(\phi^3-\phi)+N_3(1-\phi^2)\bigr]=0.
$$

Each row is divided by its lumped mass and the tanh Jacobian, matching the
existing latent-residual treatment. Natural homogeneous Neumann conditions
enter through the weak form. This sampled P1/lumped training loss is distinct
from the independently solved CG2/consistent-mass FEM numerical reference.

FEM does **not** require evaluating the network on the whole mesh each update.
Its sampled rows retain their complete finite-element support. On this uniform
tetrahedral mesh, the assembled stiffness has six off-diagonal neighbors per
interior node, just like this particular nonlocal stencil. Both arms therefore
use 1,792 padded core/halo query slots. This fact does not extend to every mesh,
element order or nonlocal horizon.

Final-weight results on the same RTX PRO 6000 Blackwell Server Edition:

| Diagnostic | Nonlocal PINO | FEM PINO |
|---|---:|---:|
| Native reference: 8-case mean phase relative L2 | 0.1790% | 0.0745% |
| Native reference: sample standard deviation | 0.0351 percentage points | 0.0156 percentage points |
| Independent local FEM: case 005 phase relative L2 | 0.1156% | 0.1934% |
| Warm update median | 12.05 ms | 12.09 ms |
| Warm update plus sampling/preparation median | 14.10 ms | 14.22 ms |
| Full training process wall time | 276.73 s | 277.10 s |
| Peak active GPU memory | 1.455 GiB | 1.308 GiB |

Errors are unweighted norms over all five saved times and \(24^3\) diagnostic
nodes per sample, followed by the sample mean. They are not continuous or
full-training-grid norms. The local reference is the previously user-accepted
single case described above; its original strict refinement gate remains
unpassed. Native and local references differ by 0.1474% on case 005. Thus the
reference choice can reverse the ranking, and this one initialization does not
establish a general accuracy advantage. No substantial speed advantage appears
when both methods use the same complete-support sampling.

Independent element/row tests pass. Initial model/optimizer states, all 10,000
condition/time/core draws, reconstructed core IDs and saved/current training
sources were checked. Reference labels are used only for evaluation.
[Direct-path validation and results](../../artifacts/melting_fem_comparison_validation.json)
record the final weights, physical matching, source checks and timing scope.

```bash
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_operator_compare_nonlocal.py --seed=42
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_operator_compare_fem.py --seed=42
```

Run these sequentially with the same execution environment. The finite launcher
and final audit are recorded in the active FEM comparison task; no new direct
FEM solve or published default change is required for this pilot.

### Matched operator local-AD extension

The explicit [local-AD configuration](configs/train_operator_compare_local_ad.py)
adds the missing random-ellipsoid **operator** control. Earlier thin-interface
AD runs were single-initial-condition PINNs and cannot substitute for this arm.
Keep the same network, Adam10k, 16 online ellipsoids, 8 shared random times,
rolling 256 core queries and hard initial lift. Only the spatial derivative
and its boundary treatment change; production defaults are unchanged.

With \(u=u_0+t f_\theta\), \(u_0=s_0/(\sqrt{2}\epsilon^*)\) and
\(\phi=\tanh u\), the local residual is

$$
r_u=u_t-N_1\left(\Delta u-2\tanh(u)|\nabla u|^2\right)
-N_2\tanh(u)+N_3.
$$

Time JVP and spatial directional JVPs differentiate the learned correction.
Each spatial query reads the common encoded initial volume independently;
batched coordinate tangents therefore give pointwise derivatives, without a
space-time Jacobian. Spatial cross-attention and subsequent time FiLM retain
their original arrangement.

The known Euclidean initial distance uses a bisection solver. AD through its
branch decisions would give incorrect geometry derivatives. Its gradient and
Laplacian are instead obtained analytically from the unique closest ellipsoid
surface. For outward distance \(d=-s\), normal \(n\), and surface shape operator
\(S\), \(\nabla s=-n\) and \(\nabla^2s=-S(I+dS)^{-1}\). Medial-axis
singularities are explicitly checked, without clipping the derivatives or
changing the prescribed IC. Sphere formulas, rotated-ellipsoid finite
differences, independent physical-PDE differentiation and actual network jets
validate this implementation.

Local AD adds 96 fresh, balanced face samples per update and the unit-weight
mean square of \(\partial_n\phi=\operatorname{sech}^2(u)\partial_nu\).
The PDE retains its original L1 norm. Boundary sampling uses an independent
random stream; it does not alter the shared condition/time/core draws. The
initial diffuse tail is not exactly compatible with zero flux at the outer
wall; this original initial-boundary incompatibility is retained, not removed
by changing the initial condition. Graph methods retain their natural boundary
rows. Core/halo metadata is still prepared for exact sampling alignment, but
only genuine core coordinates enter the AD PDE network evaluation.

```bash
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_operator_compare_local_ad.py --seed=42
```

The finite three-method queue and independent audit are
`docs/tasks/melting_threeway_queue.py` and `melting_threeway_audit.py`. It runs a
resource probe, then fresh matched controls on the same GPU after the preceding
experiment exits. The new controls use64native-reference tests; the single
independent CG2 case stays a separately qualified diagnostic. Before training,
`docs/tasks/melting_test64_reference.py` preserves the original10reference files
byte-for-byte and adds56ellipsoids with extension seed20261114. Four bounded CPU
workers use the unchanged RK4 solver; each full-cube trajectory must pass the
original dt/dt2 and physical-range checks before the new bank is accepted.
The completed bank is
`/root/autodl-tmp/data/icemelting3d/operator_ellipsoids_test64_20261114_v1`.
The 56 new references took 726.56 s with four workers/two cores each. Their
maximum full-128³-snapshot relative difference between time steps 0.005 and
0.0025 is 1.505e-7, below the unchanged 1e-5 gate; physical ranges pass and the
original ten files remain byte-identical. This checks native time convergence,
not spatial/local-continuum accuracy. Neural evaluation uses 24³ diagnostic
coordinates at five saved times, not every 128³ reference node. The
[reference-bank validation](../../artifacts/melting_test64_reference_validation.json)
records parameters, times, cohort and query shapes. Older eight-case results
and their original bank remain unchanged.
All three new comparison presets explicitly set `operator.monitor_split=test`:
every250updates, including step zero, they evaluate all64test ellipsoids
sequentially and save per-sample space-time errors and their mean. The run's
`monitoring.json` records the exact split and ordered indices. These are reused
test inputs, not blind validation or training labels; final fixed-budget weights
remain the reported model. Historical production presets without this option
retain their separate two-case monitoring. New wall times include the increased
evaluation work.
#### Three-method accuracy and cost

The three matched seed-42 cold 10k checkpoints use the same 64 held-out
ellipsoids and five saved times. FD volume errors use 24³ diagnostic nodes.

| Method | FD pooled phase L2 | FD phase L2 at 5 s | Separate local FEM case 005, pooled |
|---|---:|---:|---:|
| Nonlocal | 0.1767% | 0.1154% | 0.1928% |
| Local AD | 0.1302% | 0.2025% | 0.1208% |
| FEM PINO | 0.0911% | 0.1411% | 0.0671% |

![Three-method mean phase error against local FD at the five physical times](../../assets/pino-studies/icemelting3d_three_method_fd_physical_time.png)

The final checkpoints supply the mean of 64 sample errors at each saved
physical time. [Editable PDF](../../assets/pino-studies/icemelting3d_three_method_fd_physical_time.pdf).

![Three-method pooled phase-error distributions against local FD](../../assets/pino-studies/icemelting3d_three_method_fd_distribution.png)

Each violin pools the five times into one norm per geometry. The log-error
Gaussian density estimate uses Scott bandwidth and internal quartiles.
[Editable PDF](../../assets/pino-studies/icemelting3d_three_method_fd_distribution.pdf).

FEM PINO gives the lowest pooled FD phase error. Nonlocal gives the
lowest mean at 5 s. The [original direct-reference training histories](../../artifacts/pino_three_method_figures.json)
and separate CG2 check document the original matched training study.

| Method | Cold training process | Warm inclusive median | Active peak |
|---|---:|---:|---:|
| Nonlocal | 6.89 min | 15.81 ms | 1.45 GiB |
| Local AD | 10.37 min | 25.17 ms | 1.70 GiB |
| FEM PINO | 7.35 min | 16.16 ms | 1.31 GiB |

All three runs used the same RTX PRO 6000 Blackwell Server Edition
(UUID `GPU-85fe6412-636e-5d3c-d5f0-d1e9523c3faa`). Cold time includes setup,
compilation, preparation, all in-training evaluations and final native prediction
saving. It excludes reference generation and the separate final audit. The warm
inclusive median sums synchronized update, condition preparation and spatial
preparation/transfer after the first step; it excludes evaluation and is not
an isolated derivative-kernel timing. Active peaks are allocator arrays, not
the much larger reserved memory pool. AD retains common core/halo preparation
for exact input matching, though its PDE evaluates only 256 cores and 96 face
points. Nonlocal is faster than AD here; sampled FEM PINO has similar warm
cost to Nonlocal and does not need full-mesh network evaluation.

[Selected figures and exact reproduction inputs](../../artifacts/pino_three_method_figures.json)
and [measured resources and local-case values](../../artifacts/melting_three_method_resources.json)
retain direct paths to the final weights, configurations, reference bank and
independent audit. Figures use embedded/editable Helvetica text and NPG colors
at 85×60 mm. The README and local website use identical PDF/PNG files.


### Controlled time-feature fusion study

This completed comparison keeps nonlocal spatial derivatives, time JVP,
width 48, 16 fresh ellipsoids per update, eight shared random times, rolling
256 core queries, the hard latent initial condition and Adam 10k. Decoder FiLM
uses spatial-only cross-attention followed by time modulation at every hidden
decoder layer. Joint queries project concatenated spatial/time Fourier features
into attention, followed by unmodulated decoder layers. Both encode each
initial volume once; the joint model repeats attention across times.

The common initial encoder/attention/spatial-projection/decoder arrays and all
actual condition/time/core draws pass exact checks. Time modules differ:
85,825 versus 71,665 stored numeric entries, including frozen frequencies,
with 70,849 shared entries. Full initial/optimizer trees are therefore not
identical and this is not an equal-capacity study. Both use final 10k weights
and all 64 test ellipsoids every 250 updates, including zero. Reference
trajectories enter evaluation only.

| Temporal conditioning | FD pooled phase L2 | FD phase L2 at 5 s | Separate local FEM case 005, pooled |
|---|---:|---:|---:|
| Decoder FiLM | 0.1767% | 0.1154% | 0.1928% |
| Joint (x,t) query | 0.1391% | 0.2152% | 0.1302% |

![Temporal conditioning FD phase error at the five physical times](../../assets/pino-studies/icemelting3d_time_fusion_fd_physical_time.png)

Each point uses the final checkpoint and all 64 ellipsoids at that physical
time. [Editable PDF](../../assets/pino-studies/icemelting3d_time_fusion_fd_physical_time.pdf).

![Temporal conditioning pooled FD phase-error distribution](../../assets/pino-studies/icemelting3d_time_fusion_fd_distribution.png)

The violin shows one pooled phase error per geometry. The log-space density
uses Scott bandwidth and internal quartiles.
[Editable PDF](../../assets/pino-studies/icemelting3d_time_fusion_fd_distribution.pdf).

Joint query gives the lower pooled error and FiLM gives the lower 5 s error
in this matched seed. The original training histories use the direct
reference. [FD plotting data and sources](../../artifacts/melting_fd_ablation_figures.json).

| Temporal conditioning | Cold training process | Warm inclusive median | Active peak | Stored entries |
|---|---:|---:|---:|---:|---:|
| Decoder FiLM | 6.89 min | 15.81 ms | 1.45 GiB | 85,825 |
| Joint (x,t) query | 14.99 min | 60.44 ms | 9.36 GiB | 71,665 |

Both arms ran on the same RTX PRO 6000 Blackwell Server Edition
(UUID `GPU-85fe6412-636e-5d3c-d5f0-d1e9523c3faa`). Cold cost includes setup,
compilation, all in-training evaluations and final native-prediction saving,
excluding reference generation and the separate audit. Warm inclusive medians
sum synchronized loss/gradient/update, condition preparation and spatial transfer
after the first step; they exclude evaluation. Active peaks are allocator arrays,
not the reserved pool. The joint model uses fewer stored parameters yet processes
more attention queries; parameter count alone does not determine memory or cost.

[Direct checkpoints, inputs, raw errors, local diagnostic, costs and figure reproduction](../../artifacts/pino_time_fusion_figures.json)
retain the completed paired audit. Figures use editable Helvetica/NPG at 85×60 mm.
The explicit joint-query entry is `configs/train_operator_joint_query.py`.
See the [two-case task record](../../docs/tasks/archive/pino-time-fusion-comparison.md).

### Archived soft initial-condition comparison

The 64-case FD reassessment places the three completed 10k soft-IC
checkpoints at 16.63%–17.38% pooled phase error, versus 0.09%–0.18% for
the paired hard-IC counterparts. The original FEM trainer completed its
10k endpoint before the research queue stopped.
[Archived run and scoring details](../../docs/tasks/archive/melting-ablation-fd-evaluation.md).

## Three-dimensional interface figures

The existing Adam operator checkpoint also has true3Dvisualizations for the
previously randomly selected held-out ellipsoids5/9/2. Query61times on a96^3XYZ
grid, then extract the actual phi=0 interfaces using marching cubes. No future
shape law or geometric smoothing is added. These are prediction visualizations,
not new reference solves or full-grid accuracy measurements.

For paper figures, use the matte orthographic
[five-time strip](../../docs/tasks/archive/melting-paper-3d-single.png)
([PDF](../../docs/tasks/archive/melting-paper-3d-single.pdf)) or the
[three-input gallery](../../docs/tasks/archive/melting-paper-3d-snapshots.png)
([PDF](../../docs/tasks/archive/melting-paper-3d-snapshots.pdf)). Sample2 is the
most elongated of this existing random trio based only on initial semiaxes.
All panels retain identical bounds, aspect and camera; time is0,1.25,2.5,3.75,5s.
The [time-colored3Dcontour overlay](../../docs/tasks/archive/melting-paper-3d-overlay.png)
([fully vector PDF](../../docs/tasks/archive/melting-paper-3d-overlay.pdf))
combines silhouettes and three orthogonal interface-intersection curves.
An optional [nested cutaway](../../docs/tasks/archive/melting-paper-3d-cutaway.png)
removes a front quadrant only for display; it must not be presented as a physical
hole. Different colors represent different times, not simultaneous phases.

PDF/SVG keep labels/axes/curves vector; dense filled surface layers are
rasterized at high resolution. PNG figures use450dpi. Reusable field/mesh data:
`/root/autodl-tmp/data/icemelting3d/operator_render3d_v1`.
[Task, scripts and verification](../../docs/tasks/archive/melting-operator-3d-render.md).
Optional mesh/render packages were installed in an isolated temporary environment;
training dependencies and the checkpoint remain unchanged. The earlier decorative
animation is retained as a preview; paper-style figures are the recommended output.

## Interface-thickness research controls

The optional `configs/train_thin_interface.py` and
`configs/train_extreme_interface.py` presets are single-sphere PINN studies
entered through `train.py`; they do not change the operator-learning default.
They pair SOAP initialization, actual collocation draws and time JVP across
local AD and nonlocal spatial derivatives. The extreme preset uses explicit
`nl.normalization=raw|moment` and separates changing the horizon from jointly
refining point spacing and horizon. `moment` applies one interior second-moment
factor to every edge; it does not renormalize individual boundary rows.

The extreme study evaluates against an independently refined radial local
far-field surrogate, qualified against the Neumann cube and by space, time
and outer-boundary checks. It is not an exact spherical reduction of cube
boundary conditions. Geometry-only cube quadrature resolves thin interfaces;
reference trajectories are never used as training labels. Numerical failures
retain the last finite model and are distinguished from completed high-error
training. See the [completed thickness study](../../docs/tasks/archive/thin-interface-derivative-study.md)
and [completed extreme/horizon study](../../docs/tasks/archive/extreme-interface-horizon-study.md)
for budgets, configurations, qualifications and direct artifact paths.

Under the matched cold10k recipe, both methods fail to learn accurate motion
at the three extreme thin widths despite finite states. Horizon changes,
global moment normalization and joint point-spacing/horizon refinement do not
recover accuracy. The saved models show an output-coordinate amplitude
shortfall; this is not evidence of intrinsic AD instability or an accurate
nonlocal stability advantage. These research controls do not replace the
validated operator-learning configuration.

## Project split (2026-10-24)

This example belongs to `nonlocal-pinn`. Install the project and run from its
repository root; existing external data/output paths are retained. Shared
implementation paths changed during the split; see
[the source map](../../docs/migration/source-map.json) and
[migration notes](../../docs/migration/README.md).

</details>
