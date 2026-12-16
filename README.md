# nonlocal-pino

Physics-only neural operators and PINNs for phase-field dynamics, using nonlocal
spatial operators and shared spatial/time network evaluation. The PINO examples
learn families of solutions from known initial fields, geometry or material fields;
**positive-time reference solutions are used only for evaluation**.

Source code is hosted at [NanxiiChen/nonlocal-pino](https://github.com/NanxiiChen/nonlocal-pino).

The [technical report site](https://nanxiichen.github.io/nonlocal-pino/) covers
the architecture, nonlocal spatial calculus, training strategies and the five
main PINO cases. See the [local build guide](website/README.md).

![Nonlocal PINO with patch or point inputs, a spatial decoder using cross-attention, a time decoder and physics loss](assets/pino-architecture/pino_master_figure.png)

[Full-width paper figure (PDF)](assets/pino-architecture/pino_master_figure.pdf) ·
[Zoomable SVG](website/architecture.svg) ·
[Figure source and settings](artifacts/pino_master_figure.json).

## Diffusion around an insulating baffle

A tracer starts to the left of a thin wall. It can reach the right chamber by
diffusing through the opening above the tip. Sealing that opening provides a
zero-transfer control.

### Direct integration with and without visibility

On the same particles, we switched only the rule that removes bonds crossing
the wall. With the tip sealed, the right chamber gained **13.7555%** of the
initial total mass when those bonds were present. With visibility on, the
right chamber stayed empty at all 51 times, matching independent local FEM.
With the tip open, the filtered graph transported **0.5956%** around the tip
by time 0.025, compared with **0.7494%** in FEM.

![Right-chamber mass with the tip open or sealed. Removing bonds across the wall eliminates sealed-chamber leakage. The detail shows the remaining open-tip difference from FEM.](assets/pino-studies/thin-baffle-visibility/thin-baffle-visibility.png)

[Paper figure (PDF)](assets/pino-studies/thin-baffle-visibility/thin-baffle-visibility.pdf) ·
[Exchange by path (CSV)](assets/pino-studies/thin-baffle-visibility/mass_exchange.csv) ·
[Endpoints (CSV)](assets/pino-studies/thin-baffle-visibility/endpoints.csv) ·
[FEM curves (CSV)](assets/pino-studies/thin-baffle-visibility/reference.csv) ·
[Reproduce the experiment](assets/pino-studies/thin-baffle-visibility/README.md).

### Trained PINN comparison

The nonlocal PINN uses the same visible bonds. Both local AD PINNs evaluate
the PDE inside the fluid. One also penalizes the normal concentration gradient
at wall points.

![Bonds across the wall are removed and bonds across the opening are kept. Four curves show tracer mass in the right half over time.](assets/pino-studies/thin-baffle-wall-treatment.png)

The curves show right-side mass as a percentage of the initial total. Each PINN
line averages three runs trained for 36,000 steps on one geometry. At the final
time, the nonlocal PINN predicts **0.908%** and the independent local FEM gives
**0.749%**. The AD runs give **2.171%** with the wall loss and **−1.168%** with
interior sampling alone. The negative value is an unphysical model prediction.
[Method and setup](https://nanxiichen.github.io/nonlocal-pino/spatial-calculus.html#diffusion-around-an-insulating-baffle) ·
[Editable PDF](assets/pino-studies/thin-baffle-wall-treatment.pdf) ·
[Curve data](assets/pino-studies/thin-baffle-wall-treatment.csv).

## Physics-only neural-operator examples

| Main example | What varies between samples | Physical model / horizon | Representative phase relative L2 | Reference / evaluation scope |
|---|---|---|---:|---|
| [Ice melting 3D](examples/icemelting3d/README.md#pino-overview) | Initial ellipsoid axes, center and rotation | Driven Allen–Cahn, 5 s | 0.1066% pooled / 0.1778% terminal | Independent local FD, 64 held-out ellipsoids |
| [Electropolish 2D](examples/electropolish2d/README.md#pino-overview) | Initial rough metal/electrolyte interface | Coupled KKS AC/CH, 5 s | 1.2141% pooled / 1.0168% terminal | Independent local FD101, 64 unseen inputs |
| [Spinodal 2D](examples/confined_ch2d/README.md#independent-fem-generalization) | Positions and radii of two impermeable holes | Confined Cahn–Hilliard, T=3 | **4.6871% pooled / 4.7824% terminal** | Independent local FEM, 64 new acceptance geometries; 44/64 below 5% |
| [Two-phase flow 2D](examples/channel_nsch2d/README.md#three-method-accuracy-and-cost) | Independent smooth upper/lower channel profiles | Fully coupled incompressible NS–CH, T=6 | 1.6717% pooled / 1.9463% terminal | Natural scalar no-flux PINO against independent mixed FEM, 64 held-out channels |
| [Ceramic-particle corrosion 2D](examples/particle_corrosion2d/README.md) | Positions, sizes and shapes of six inert particles around a fixed pit | Coupled KKS AC/CH, 350 s | **3.3608% pooled / 6.2477% terminal** | Independent local P1 FEM, 64 held-out geometries |

Each row averages phase errors over 64 test inputs for the same verified
Nonlocal checkpoint used in the main gallery and both overview distributions.
Selection uses the lowest observed mean pooled phase error on each local
benchmark. Pooled errors cover the saved trajectory and terminal errors use
its final frame. The example READMEs document the training defaults and
paired controls. [Checkpoints, per-sample scores and gallery rankings](artifacts/pino_best_nonlocal_table_main.json). Spinodal remains
in the existing `confined_ch2d` directory; the full NS–CH operator is
`channel_nsch2d`, distinct from the prescribed-flow `twophase2d` pilot.

| Example | Condition encoder and queries | Selected training strategy |
|---|---|---|
| Melting |3D initial volume -> patch tokens -> query cross-attention | Adam 10,000, B16; hard IC; tanh latent residual; background rolling core+halo pool |
| Electropolish | 2D initial image -> patch tokens -> spatial cross-attention -> time FiLM | Adam 10,000, width 96, B8, 16 shared times; original AC/CH + soft IC/BC, five balanced losses; background rolling core+halo pool |
| Spinodal | Boundary and domain-function point streams -> normalized cross-attention | Cold SOAP, width 384, batch 16, 20k coarse then 14k fine updates, 1,024 rolling geometry slots, time JVP, prescribed initial phase and conserved mass |
| Two-phase flow | Boundary and domain-function point streams -> normalized cross-attention | 20,000 SOAP updates, width 192, learning rate 1e-3 to 1e-5. Eight rolling geometries split across two GPUs, 36 times per geometry. Regional scalar diffusion, hard flow and initial data, time JVP and fixed residual scaling. |
| Ceramic-particle corrosion | Boundary and initial-field point streams with coordinate-only queries | Adam 20,000, width 256, B4, 32 random times; rolling geometry/core+halo; original five balanced losses; time JVP; fixed-linear parameter adjoints and autotuning off |

Regular domains use patch tokens; irregular geometry uses physical point sets
with boundary arc-length/domain-area measures. Queries carry coordinates/time,
without query-local initial-field features. Each operator prepares spatial
features once and shares that work across times; temporal derivatives use JVP.
Online initial fields are fresh continuous draws. Geometry pools roll in newly
constructed **operators/known inputs**, without solving training trajectories.

The Melting spatial-sampling control uses a background rolling pool of 256
cores and 32 initial sets, trained cold for 10,000 Adam updates. Its rolling endpoint gives
0.2244% pooled and 0.2837% terminal phase L2 on the 64 local FD tests.
The paired fixed-pool endpoint gives 0.1449% and 0.2253%. Late checkpoint
rankings fluctuate.
The [case comparison](examples/icemelting3d/README.md#spatial-sampling-controls)
records this endpoint dependence and the reused test cohort.

Electropolish uses a bounded background spatial producer. With the same
width-96, 16-time, 10,000-step recipe, rolling improves phase L2 from
1.747% to 1.547% in one paired seed and from 2.633% to 2.465% in the other.
Warm steps cost about 4–5% more on the current RTX 4090. The default uses
256 cores and preserves each complete halo. See the
[paired results](examples/electropolish2d/README.md#current-rolling-pool-default)
for concentration errors, timing and evaluation scope.

Completed nonlocal/local-AD controls, final-weight error distributions and
three-input reference/prediction comparisons are documented for
[Electropolish](examples/electropolish2d/README.md#current-rolling-nonlocallocal-ad-research-control)
and [ceramic-particle corrosion](examples/particle_corrosion2d/README.md#opt-in-matched-rolling-nonlocallocal-ad-study).
The violins show one strictly paired initialization (seed 42), with 64 test
inputs per method. Each input's phase and concentration channels are separately
normalized using discrete L2 over the complete space-time evaluation grid,
then averaged equally; the headline error averages these 64 input-level values.
Particle references use independent local FEM, and Electropolish uses local FD.
[Figure provenance](artifacts/pino_derivative_comparisons.json) preserves exact
saved configurations, checkpoints, metric definitions and external data paths;
[CPU regeneration](assets/README.md#nonlocallocal-ad-comparisons) rebuilds the
four compact comparison images. These controls do not replace selected SOTA
results above or establish a universal accuracy/speed advantage.

The [two-phase channel three-method comparison](examples/channel_nsch2d/README.md#three-method-accuracy-and-cost)
evaluates the frozen models against independent FEM trajectories on the same
64 held-out geometries. At 20,000 updates, mean phase errors are **1.67% / 2.16% / 4.78%** for the natural-flux Nonlocal, Local AD and FEM PINOs. Mean velocity errors are 1.83% / 2.15% / 4.52% in the same order. The convergence curves follow one development geometry at 41 checkpoints. Each violin summarizes the final model on all 64 held-out channels. [Development convergence](assets/channel-natural64/channel-natural-convergence.pdf) · [Held-out distributions](assets/channel-natural64/channel-natural-distribution64.pdf) · [Paired scores for all four fields](assets/channel-natural64/channel-natural-distribution64.csv).

The [Electropolish three-method comparison](examples/electropolish2d/README.md#three-method-accuracy-and-cost)
uses final 10k weights with 41 complete evaluations of 64 common local-FD inputs.
Phase errors are 1.9713% / 4.3904% / 1.8486%(Nonlocal / Local AD / FEM PINO); concentration
errors are 2.3563% / 5.1374% / 2.2072%. Its component convergence/distribution figures
retain all actual observations. Cold/warm timing, active memory, common-input
qualification and single-initialization limits are recorded alongside the figures.


The [Melting three-method comparison](examples/icemelting3d/README.md#three-method-accuracy-and-cost)
uses final 10k weights and 64 local FD references. Phase means are
0.1767% / 0.1302% / 0.0911% (Nonlocal / Local AD / FEM PINO), on 24³
queries and five times. Cold times from the original trainings are
6.89 / 10.37 / 7.35 minutes.

The Spinodal PINO trained from a cold start for 5 h 58 min on rolling geometries.
On 64 new geometries held out from training and checkpoint selection, its mean
space-time phase error against independent FEM was **4.6871%** (95% bootstrap
interval 4.1927–5.2217%). The 95th percentile was 9.0438%, the worst case
was 11.9636%, and 44 of 64 cases fell below 5%. The fixed-pool control averaged
5.0250% on the same cases. The 95% interval for the paired mean gain of
0.3379 percentage points spans zero.
[64-case FEM evaluation](examples/confined_ch2d/README.md#independent-fem-generalization). The same frozen PINO averaged 4.5525% against direct integration of its calibrated graph. The direct graph solution averaged 1.8182% against FEM. [Matched 64-case comparison](examples/confined_ch2d/README.md#how-closely-does-the-frozen-pino-reproduce-its-graph-solver).

On six matched geometries, changing the spatial graph reduced the mean phase
error of **direct nonlocal integration** against FEM from **31.73% to 2.07%**.
The original 50k PINO study used eight development geometries and the earlier
graph. [Direct-solver study](docs/tasks/archive/spinodal-spatial-only-bdf.md#compact-direct-controls)
· [Historical eight-case tables and figures](https://github.com/NanxiiChen/nonlocal-pino/blob/7f45d1e8fb617519bcbd642c8489b9daa631507b/examples/confined_ch2d/README.md#spatial-method-accuracy-and-cost).

[Editable comparison PDF](assets/pino-spinodal-online/confined_ch2d_online_comparison.pdf) ·
[Independent FEM/PINO fields](assets/pino-spinodal-online/confined_ch2d_online_fields.png) ·
[Publication settings and provenance](artifacts/spinodal_online_publication.json).

[Complete cold training costs](docs/PINO_COMPARISON_FIGURES.md#cold-training-wall-clock-cost)
include initialization, compilation, all updates/evaluations and final writes;
parent-process timing is reported separately from warmed update costs.
[Direct timing provenance](artifacts/pino_training_wall_costs.json) records GPU
identity and the approximate historical channel interval.

The [Electropolish temporal comparison](examples/electropolish2d/README.md#controlled-time-feature-fusion-study) uses optimized time JVP. FiLM and joint query give **1.692% / 1.579%** mean error and **20.67 / 34.20 min** of complete cold wall time.

The [Ceramic temporal comparison](examples/particle_corrosion2d/README.md#controlled-time-feature-fusion-study) uses optimized time JVP. FiLM and joint query give **4.083% / 3.978%** mean error and **47.60 / 170.14 min** of complete cold wall time. Both Ceramic runs use adaptive causal weighting.

The separate [Melting temporal control](examples/icemelting3d/README.md#controlled-time-feature-fusion-study) reports 10k FiLM and joint-query phase errors of 0.1767% and 0.1391% on 64 local FD references. The complete cold wall times are 6.89 and 14.99 min.

### Field evolution and test-set coverage

Each main figure follows **three of 64** test samples through five times. Best, middle and worst are the samples ranked 1st, 32nd and 64th by full-trajectory phase error. The companion figures follow physical changes across the
test set or compare fields at a common stage of the dynamics. [Figure index, sample IDs, data and reproduction](assets/pino-case-coverage/README.md).

| Case | Main figure | Multi-sample physical comparison |
|---|---|--- |
| 3D ice melting | [Melting surface and XY slice](assets/pino-main/icemelting3d.pdf) | [Solid volume through time](assets/pino-case-coverage/icemelting3d-solid-fraction.pdf) · [24 terminal fields](assets/pino-case-coverage/icemelting3d-terminal24.pdf) |
| Electropolish | [Dissolving interface](assets/pino-main/electropolish2d.pdf) | [24 terminal fields](assets/pino-case-coverage/electropolish2d-terminal24.pdf) · [Roughness and mean recession across 64 profiles](assets/pino-case-coverage/electropolish2d-interface-evolution.pdf) |
| Confined Spinodal | [Phase separation on held-out FEM geometries](assets/pino-case-coverage/spinodal-evolution.pdf) | [Terminal phase fields for 24 of 64 geometries, evenly spaced in draw-ID order](assets/pino-case-coverage/spinodal-terminal24.pdf) |
| Two-phase channel flow | [Best, middle and worst of 64 held-out channels](assets/channel-natural64/channel-natural-ranked64.pdf) | [First 24 of 64 PINO phase fields with FEM interface contours at time 4](assets/channel-natural64/channel-natural-midpass24.pdf) |
| Ceramic-particle corrosion | [Corrosion around six particles](assets/pino-case-coverage/ceramic-evolution.pdf) | [Terminal PINO fields and FEM contours on 24 randomly selected geometries](assets/ceramic-full64/ceramic_fronts24.pdf) |

![Space-time phase error distributions for all five Nonlocal PINO test cohorts](assets/pino-studies/spatial-method-phase-errors/phase-error-violins.png)

Each violin summarizes 64 test inputs on a logarithmic axis. For each case,
the plot uses the verified Nonlocal checkpoint with the lowest observed mean
phase error on the common local benchmark. The three-method figure uses the
same checkpoints and scores. Solid lines mark medians and dashed lines mark
quartiles.
[Editable PDF](assets/pino-studies/spatial-method-phase-errors/phase-error-violins.pdf) ·
[All 320 input errors](assets/pino-studies/spatial-method-phase-errors/phase-error-violins.csv) ·
[Three-method comparison](assets/pino-studies/spatial-method-phase-errors/pino_spatial_phase_error_distributions.pdf).

The [full Ceramic test-set report](assets/ceramic-full64/README.md) compares the three
original 20k PINOs against independent FEM on all 64 geometries. The 24-front
overlay uses that study’s Nonlocal PINO (3.8175% mean pooled phase error).
The overview table, main gallery and both distribution figures use the 20k
checkpoint trained on a fixed library of 256 geometries (3.3608%). The
default rolling-pool run scored 3.6965% on the same cohort. The report includes
per-case phase and concentration errors, 24 geometry-selected corrosion fronts
and particle-wall flux measurements for all 64 cases.

Run from the repository root, one GPU job at a time:

```bash
source .venv/bin/activate
python -m examples.icemelting3d.train --config=examples/icemelting3d/configs/train_operator.py
python -m examples.electropolish2d.train --config=examples/electropolish2d/configs/train_operator.py
python -m examples.confined_ch2d.train --config=examples/confined_ch2d/configs/train_operator.py
XLA_PYTHON_CLIENT_MEM_FRACTION=0.97 python -m examples.channel_nsch2d.train
```

The Spinodal command above retains the historical production recipe; the current compact rolling study has [separate exact commands](docs/tasks/archive/spinodal-online-cold-jvp.md).

The featured natural-flux channel run took 4.76 hours on two RTX 6000D GPUs. [Natural-flux configuration and launch command](docs/tasks/archive/channel-natural-neumann-dual.md#reproduction). The no-argument channel command above selects the explicit-Neumann control, which used 83.50 GiB of peak active memory on a 96 GB GPU. Its
trainer recorded 9.16 h, and the complete process took approximately 9.18 h. Its README also records historical smaller-memory controls
with different time-sampling/budget settings. The other three commands explicitly select PINO; their
no-argument `train.py` entries retain single-IVP PINN defaults. All launchers
create fresh runs. Existing evaluation banks and direct artifact paths must be
available; reference preparation commands are in each example.

The ceramic-particle **SOTA training default** selects the six-particle width-256
nonlocal recipe with rolling inputs and fixed-linear parameter adjoints. Its
canonical cold 20k validation gives 4.0902% channel-mean space-time relative error
on 64 held-out local-FEM cases, with phase error 3.6965% and concentration
error 4.4839% for the tested initialization. This metric differs from the four-case quadrature-weighted
overview above. Training takes 42.72 min on RTX PRO 6000 Blackwell. Its
input preparation and launch commands are in the [corrosion run guide](examples/particle_corrosion2d/README.md#run-the-documented-case).

Seeds are runtime provenance through `--seed`, not tuned strategy fields.
Defaults use ordinary compilation and reject a conflicting inherited
`--xla_gpu_deterministic_ops=true`. Saved configurations govern old checkpoint
replay; checkpoints/references load by direct paths, without file hashes.

## Other examples and single-problem PINNs

- [Heterogeneous corrosion 2D](examples/heterogeneous_corrosion2d/README.md): activation-controlled material-map PINO pilot with fixed initial pit/geometry. Mild cold5000 phase L2 0.795% native/1.010% local FV; stronger spatial contrast with width96/cold10000 gives0.865%/1.227% on4 held-out materials and substantially larger asymmetric growth. A matched Adam local-AD control gives0.872% against the same local FV target, with17.92ms versus nonlocal14.60ms warm updates. The example records SOAP failure controls, material-response diagnostics and remaining concentration-residual limitations.
- [Corrosion2D](examples/corrosion2d/README.md): KKS pit corrosion, matched-graph/local-AD controls.
- [Corrosion1D](examples/corrosion1d/README.md): Earlier one-dimensional implementation.
- [Elasticity2D](examples/elasticity2d/README.md): Nonlocal elasticity with independent FEM.
- [Precipitate2D](examples/precipitate2d/README.md): Periodic coherent elastic precipitation with mechanical equilibration.
- [Two-phase prescribed flow](examples/twophase2d/README.md): Periodic CH transport/deformation with prescribed velocity, without coupled NS.
- The four main example directories also retain their original single-problem
  PINNs and research controls. In particular, confined CH's no-argument PINN
  uses 30 time windows; its geometry PINO uses one global-time operator.
- [Elasticity PINO design](docs/design/pino_elasticity2d.md) remains a design document.

Single-problem defaults, seed checks and local/nonlocal controls are documented
in the corresponding READMEs. Their error values should not be substituted for
operator errors over varying inputs.

## Setup and use

```bash
uv sync --frozen
source .venv/bin/activate
python -m examples.electropolish2d.train --helpshort
python -m unittest discover -s tests -v
```

Use this project's own `.venv`. The lockfile preserves the source dependency
versions and CUDA13 JAX choice. CPU checks use `JAX_PLATFORMS=cpu`.
FEniCS reference/checking commands run separately in `fenicsenv` with
`PYTHONPATH=.:src`; do not combine the two environments. Examples use explicit
configuration files; review their external paths before launching a new run.

## Structure

```text
src/nonlocal_pinn/
  operators/ geometry/ nn/ training/ baselines/ io/
examples/                 # case geometry, BCs, configs, CLI and formulations
assets/pino/              # compact README evolution figures
assets/pino-setups/       # setup PNG previews, editable PDFs and legacy SVGs
website/                  # static technical report source and build
tests/                    # existing focused numerical/restart regressions
artifacts/index.yaml      # external artifact ownership, JSON-compatible YAML
scripts/check_artifacts.py
docs/                     # rules, progress, decisions, deferred issues, tasks and migration
```

Shared code lives in the package; examples keep case definitions and stable
config entry paths. The project has no runtime import from the other project
or the source checkout. FEM references remain independent of PINN operators;
the [coupled residual experiment](examples/corrosion2d/README.md) additionally
uses direct integration of the same graph to isolate PINN optimization error.

## Artifacts and recovery

Existing `/root/autodl-tmp/data/<example>` and `tf-logs/<example>` paths are
retained. TF-log directories also hold fields, checkpoints, optimizer/replay
state and experiment scripts. New experiments use separate named outputs;
authorized historical run renames are recorded in the artifact index.
The [artifact index](artifacts/index.yaml) records current ownership; check it
with `python scripts/check_artifacts.py`.

Generated research galleries, videos, experiment arrays/checkpoints and compiler
dumps under `docs/tasks` are **local artifacts, not Git content**. Git keeps
source, Markdown, configs, metrics and regeneration scripts. Curated figures are
the deliberate documentation exception, collected in [assets](assets/README.md).
The five accepted [material setup schematics](assets/pino-setups/README.md) have
PNG previews in the example READMEs and matching editable PDFs for paper writing.
Their [publication manifest](artifacts/pino_setup_figures.json) links exact
source parameters, rendering settings and verification records; the ten files
stay below 2 MiB combined. Six earlier SVG setups remain as historical artwork.
CPU renderers reproduce prescribed inputs without learned/evolved fields. The evolution figures' direct
inputs, sample identities and regeneration command are recorded in
[figure provenance](artifacts/pino_readme_figures.json); raw arrays/weights stay
external. Figure links in
archived reports refer to optional local files; they can be restored on this
host from the direct-path [local artifact manifest](artifacts/local_files.json):

```bash
python scripts/restore_local_artifacts.py --list --all
python scripts/restore_local_artifacts.py --restore --all
python scripts/check_repository_content.py
```

Existing local files remain at their original paths. Restoration checks sizes
and exact bytes, uses no file hashes and refuses to overwrite different local
files. On another host, regenerate from the recorded data/checkpoints or make
the external archive available. Small migration fixtures remain in Git. Ignoring
and untracking outputs limits future growth; old Git history is retained and
therefore is not reduced by this cleanup.

Old run identity includes source/input/config paths and replay-store paths.
Changed package layout is a new run identity: historical in-place resume is
not promised. Use the original checkout for historical continuation, or design
an explicit checkpoint import into an isolated new run. Do not bypass checks.

Source/recovery baseline: `/root/nonlocal-KKS`, `dev@61352f1`. Verified full
history and working-tree backup: `/root/nonlocal-KKS-split-backup-20261024`.
To abandon the split, return to the original repository and its environment;
no reset, deletion or data restoration is needed. See [migration/recovery notes](docs/migration/README.md).

## Research records

[Progress](docs/PROGRESS.md), [decisions](docs/DECISIONS.md),
[development](docs/DEVELOPMENT.md), [numerical rules](docs/NUMERICAL_METHODS.md),
[JAX rules](docs/JAX_GUIDELINES.md), and [plotting guidelines](docs/PLOTTING_GUIDELINES.md).
Original history remains available in
Git and the source checkout; the new dashboard does not duplicate old logs.

Mesh generation additionally uses the explicit `mesh` extra:
`uv sync --frozen --extra mesh` (Gmsh4.15.2, matching the baseline).

## Fixed training-library comparison

The [two-case comparison](https://nanxiichen.github.io/nonlocal-pino/#training-with-fixed-and-rolling-inputs)
shows the lowest mean error among fixed libraries up to each size. At
10,000 updates, the 128-ellipsoid run gave the lowest fixed mean for Ice
melting (0.1337%). Online sampling gave 0.0995%.
[Figure and exact-size scores](assets/pino-library-size/README.md).

The completed [Electropolish 15k study](examples/electropolish2d/README.md#fixed-initial-condition-library-size-study)
compares nested 32/64/128/256/512 fixed initial-profile libraries with continuous
online sampling, retaining rolling spatial core/halo pools and 64 local-FD tests.
Final channel means are 16.45%/12.27%/5.46%/2.12%/2.02%; online gives 1.53%.
The standalone plot shows means ± one across-sample SD. All are final 15k weights,
with one paired initialization; no universal monotonicity/online advantage follows.
[Data, reviewed figure and reproduction](artifacts/electropolish_library15k_results.json).

The Ceramic 20k study used nested libraries of 32, 64, 128 and 256 geometries.
Mean phase/concentration errors on 64 local-FEM cases were 4.5620%, 4.1456%,
3.8523% and 3.7175%, respectively. Two rolling runs gave 3.9539% and 4.0182%.
The repeat used a different seed and GPU. Continuing the second run to 30k
updates gave 3.8433%.
[Ceramic library comparison](examples/particle_corrosion2d/README.md#fixed-geometry-library-size-study)
· [20k data](artifacts/ceramic_library20k_results.json)
· [30k continuation](artifacts/ceramic_rolling30k_results.json).

## Time-derivative comparisons

The [full-grid comparison](https://nanxiichen.github.io/nonlocal-pino/#time-derivatives)
plots the distribution of space-time errors against wall time for ice
melting and ceramic corrosion. Each BDF2 update uses all 16, 32, 64 or
128 positive grid endpoints. [Editable PDF](assets/pino-full-grid/melting_ceramic_full_grid_time_log.pdf).

Earlier experiments sampled times at each update.
At 15k updates, continuous-time JVP gave a mean phase/concentration error of
1.4514% across 64 Electropolish profiles with local finite-difference references.
At 10k updates on 64 Melting ellipsoids with local FD references,
JVP gave 0.1066% phase error and BDF2 with 200 intervals gave 0.1489%.
The reports give the results and costs for all six time-derivative settings
and the separate Ceramic comparison against local FEM.
[Electropolish](https://nanxiichen.github.io/nonlocal-pino/electropolish.html#time-derivative-comparison)
· [Melting](https://nanxiichen.github.io/nonlocal-pino/ice-melting.html#time-derivative-comparison)
· [Ceramic](https://nanxiichen.github.io/nonlocal-pino/particle-corrosion.html#time-derivative-accuracy).
