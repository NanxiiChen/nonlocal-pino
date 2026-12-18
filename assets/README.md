# README figures

The [five case figure pairs](pino-case-coverage/README.md) show phase evolution
and compare physical trajectories, mid-channel passage or terminal interfaces across geometries. The [violin figure](pino-studies/spatial-method-phase-errors/phase-error-violins.pdf)
shows all 320 full-trajectory errors, 64 per case. For channel flow, the [main figure](channel-natural64/channel-natural-ranked64.pdf) ranks all 64 and the [mid-channel field gallery](channel-natural64/channel-natural-midpass24.pdf) shows the first 24 in draw order. The
six original PINO evolution figures are stored in `pino/`.

| Figure | Example |
|---|---|
| [icemelting3d.png](pino/icemelting3d.png) | Random initial ellipsoids, 3D melting |
| [electropolish2d.png](pino/electropolish2d.png) | Random initial interfaces, 2D electropolishing |
| [confined_ch2d.png](pino/confined_ch2d.png) | Random holes, 2D spinodal decomposition |
| [channel_nsch2d.png](pino/channel_nsch2d.png) | Random channel walls, coupled 2D NS–CH flow |
| [heterogeneous_corrosion2d.png](pino/heterogeneous_corrosion2d.png) | Random material kinetics, activation-controlled corrosion |
| [particle_corrosion2d.png](pino/particle_corrosion2d.png) | Six random inert ceramic particles, geometry-conditioned corrosion |

The channel figure uses the selected20000-step final model and all three
predeclared reserved geometries, with the same five times and FEM contour
overlays as the earlier10000-step figure. Its source fields and per-case L2
values are recorded in the provenance manifest below.

The particle figure uses the user-accepted six-particle SI case's width256
20000-step final model on the first three of four development geometries,
with direct nonlocal interface overlays at actual times0,.2,.5,.8,1 (0..350s).
Independent local FEM and native errors are both audited and reported separately.
The legacy setup SVG uses the same three prescribed layouts. Historical eight-particle
regimes, controls, raw fields and checkpoints remain in external artifacts.
The numerical train_default selector is separate from this documented preset.

Keep only curated documentation images here: each PNG below 1 MiB and the six
images below 2.5 MiB in total. Raw fields, checkpoints, full galleries and videos
remain external artifacts.

## Publication setup figures

[pino-setups](pino-setups/README.md) contains the five approved material-aware
setup diagrams: PNG previews embedded in the example READMEs and matching
editable PDFs for paper writing. Each shows one prescribed initial state,
materials and concise boundary/initial-condition labels. The
[publication manifest](../artifacts/pino_setup_figures.json) records the final
source/style specifications and rendering receipts. These ten files total
about 1.39 MiB, under a separate 2 MiB budget and 1 MiB per-file limit.
The local website uses the same approved pairs.

## Historical setup and evolution galleries

`pino-setups/` also retains six lightweight legacy SVG setup schematics for
the six cases below. Each shows three prescribed inputs, the fixed physics/boundaries,
and the varying condition. They contain no predicted/evolved fields. The six
SVGs total less than320KiB and use portable vector geometry/text:

| Setup | Varying input |
|---|---|
| [icemelting3d.svg](pino-setups/icemelting3d.svg) | Initial ellipsoid center, semiaxes and orientation |
| [electropolish2d.svg](pino-setups/electropolish2d.svg) | Initial rough interface |
| [confined_ch2d.svg](pino-setups/confined_ch2d.svg) | Two hole positions/radii; same initial field |
| [channel_nsch2d.svg](pino-setups/channel_nsch2d.svg) | Upper/lower walls; same initial droplet and driving |
| [heterogeneous_corrosion2d.svg](pino-setups/heterogeneous_corrosion2d.svg) | Spatial reaction kinetics; same pit, domain and reservoir |
| [particle_corrosion2d.svg](pino-setups/particle_corrosion2d.svg) | Smooth inert ceramic positions/shapes; same pit, matrix and reservoir |

[Known-input parameters](../artifacts/pino_setup_schematics.json) preserve the
accepted illustration samples. Regenerate without training, model inference,
external arrays or reference solves:

```bash
JAX_PLATFORMS=cpu .venv/bin/python scripts/render_pino_setup_schematics.py
```

[Evolution-figure provenance](../artifacts/pino_readme_figures.json) records the exact samples,
times, source fields, checkpoints and references. Regenerate from those existing
artifacts without training or solving a reference:

```bash
.venv/bin/python scripts/render_pino_readme_figures.py --case all
```

## Nonlocal/local-AD comparisons

The historical ceramic channel-mean comparison is retained in
`pino-studies/particle_corrosion2d_fem_distribution.png` and its matching
editable PDF. It compares **Nonlocal PINO**, **Local AD PINO** and **FEM PINO**
on the same64local-FEM numerical references, with final20kweights and per-sample
channel-mean full-space-time relativeL2. Both files together are below128KiB,
with a separate1MiBper-file limit. The [publication record](../artifacts/ceramic_fem_comparison_publication.json)
links raw provenance and the CPU renderer. The current README and website use
the component figures below; older files remain available at their published
paths. The historical two-method records below are also retained.

The current component view adds `pino-studies/particle_corrosion2d_component_`
`convergence`/`distribution` PNG/PDF pairs. All four files total307,994bytes,
below a separate512KiB collection/1MiB-per-file budget. It retains the same three
20k models: final64case phase/concentration violins, and21four-development-case
raw/LOWESS curves with whole-trajectory bootstrap intervals. README and website
use identical files. [Direct inputs, metrics and rendering command](../artifacts/ceramic_component_comparison_figures.json)
distinguish the two cohorts/weightings; full arrays and alternate renders stay external.

The featured channel figures compare the natural scalar no-flux Nonlocal PINO, Local AD PINO and FEM PINO. The convergence figure shows their errors on one development geometry every 500 updates. The final distributions show each model's errors against independent FEM on the same 64 held-out channels. [Convergence](channel-natural64/channel-natural-convergence.pdf) · [64-channel distributions](channel-natural64/channel-natural-distribution64.pdf) · [Per-geometry scores](channel-natural64/channel-natural-distribution64.csv) · [Figure sources](channel-natural64/comparison-figures.json).

The earlier explicit-Neumann comparison has its own [64-channel distributions](pino-studies/channel_nsch2d_three_method_distribution64.pdf), [evaluation](../artifacts/channel_three_method64.json) and [independent verification](../artifacts/channel_three_method64_validation.json).

The original three-method comparisons, including the historical channel
distribution on IDs 0–2, use
`pino-studies/<example>_three_method_convergence` and `_distribution` PNG/PDF
pairs. Channel, Electropolish and Melting total510,654/345,294/215,873bytes.
The archived Spinodal `_nonlocal_fem_` figures add 262,400 bytes. They cover
two 50k models and 101 evaluations on eight development geometries. The
[original tables and figures](https://github.com/NanxiiChen/nonlocal-pino/blob/7f45d1e8fb617519bcbd642c8489b9daa631507b/examples/confined_ch2d/README.md#spatial-method-accuracy-and-cost)
document that experiment. The four cases total1,334,221bytes across sixteen files.
The separate
collection budget is4MiB for channel, Electropolish, Melting and Spinodal combined,
with1MiBper file; only completed, independently audited results are included.
[Publication inputs and reproduction](../artifacts/pino_three_method_figures.json)
record the selected direct source paths, actual cohorts, per-case final errors,
fonts, commands and exact byte counts. Full histories/bootstrap arrays stay in
the referenced external provenance. The website copies these same files;
older two-method figures and their separate budgets remain unchanged.

The current optimized time-JVP figures compare decoder FiLM with joint space-time
queries for Electro and Ceramic. The 15k Electropolish runs use 64 local-FD
profiles. The 20k Ceramic runs use 64 local-FEM geometries and adaptive causal
weighting. Each figure plots measured error against full cold wall time.
[Electropolish figure](pino-studies/electropolish2d_optimized_time_fusion_convergence.png) ·
[Ceramic figure](pino-studies/particle_corrosion2d_optimized_time_fusion_convergence.png) ·
[Figure and timing data](../artifacts/pino_core_jvp_fusion_figures.json).

The current Melting comparisons score the final checkpoints against the 64
local FD references. The spatial and temporal-feature studies show errors
at the five saved physical times and pooled error distributions.
[Figure and score data](../artifacts/melting_fd_ablation_figures.json) ·
[Original direct-reference training histories](../artifacts/pino_time_fusion_figures.json).
The [fixed and rolling input library figures](pino-library-size/README.md)
show how the number of training profiles or geometries affects each case.

`pino-comparisons/` contains two final-weight error distributions and two
physical-field sheets, separate from the selected SOTA figures above.
No checkpoint or training default is promoted by this comparison.

| Figure | Content |
|---|---|
| [Electropolish distribution](pino-comparisons/electropolish2d_distribution.png) | Final10k, seed42, 64 local-FD inputs; channel-averaged space-time relative L2 |
| [Electropolish fields](pino-comparisons/electropolish2d_fields.png) | Seed42, first three inputs, five times; local FD / nonlocal / local AD |
| [Particle distribution](pino-comparisons/particle_corrosion2d_distribution.png) | Final20k, seed42, 64 fresh local-FEM geometries; channel-averaged space-time relative L2 |
| [Particle fields](pino-comparisons/particle_corrosion2d_fields.png) | Seed42, first three fresh geometries, five times; local FEM / nonlocal / local AD |

For each input, normalize phase and concentration separately over all points
of the declared space-time evaluation grid, then average the two relative L2
errors. The violin shows these 64 input-level values; the mean averages them.
Use ordinary unweighted point norms, not channel concatenation or averages of
instantaneous errors. Electro uses 21 uniform times and 101×51 nodes; particle
uses 11 uniform times and all physical FEM nodes. For the irregular FEM mesh,
this point measure differs from earlier volume/time-quadrature diagnostics.

Scott-bandwidth KDE uses all64inputs in natural-log error coordinates.
Thin dashed lines mark the25th,50thand75thpercentiles; no dots or mean labels
are overlaid. The axis shows original error ratios, without multiplication
by100 or a percentage label. Density is per unit log-error, with area normalization
within each case. Smooth tails extend three KDE bandwidths past the observed
log extrema; these are density estimates, not additional observations. Both
cases use the first strictly audited seed42 pair, not the best-performing seed.
Other seeds, old sparse convergence plots and the original Electro43 audit
failure remain preserved in the external archive named by the source manifest.
Field sheets and their spatial phase-error labels are unchanged.

Each PNG stays below1MiB and the four together below2MiB. The two field sheets
retain256-color encoding; the two publication-style violins use lossless RGB.
Raw fields and weights stay external. The violins follow the
[plotting guidelines](../docs/PLOTTING_GUIDELINES.md): two separate55×45.72mm
figures, Helvetica6–7pt, NPG red/cyan and black text. Example names appear
in filenames and README context, not as in-figure titles. Matplotlib automatically
sets each log-axis range from its data; no y limits are prescribed.
PDF and300dpi PNG come from the same figure;
the field sheets have not been restyled.
[Source/configuration manifest](../artifacts/pino_derivative_comparisons.json)
retains direct run/model/data/source paths and all8original configurations,
plus explicit metric/grid/plot settings. [Rendering receipt](../artifacts/pino_derivative_comparison_validation.json)
retains every displayed input's per-channel errors and norms, channel mean,
quantiles, image sizes, font paths and library versions. Each case's
`publication_pdf` records its external editable PDF; the distribution's
`publication` settings record the exact style and font source. No hashes or
implicit file lookup.

Helvetica was downloaded from the user's PI-CViT `helvetica/Helvetica.ttf`
asset to `/root/.local/share/fonts/pino/Helvetica.ttf`; its direct download URL
is in the manifest. The font binary remains outside this repository. A fresh
machine needs that font at the explicitly configured path; the renderer rejects
missing or substituted fonts. Both PDFs embed TrueType glyphs and retain text
objects. PDF font/size and label-edit checks are recorded in
[the PDF validation receipt](../artifacts/pino_violin_pdf_validation.json).

References and inference commands are in the
[64-case evaluation record](../docs/tasks/archive/pino-derivative-evaluation64.md).
The [distribution record](../docs/tasks/archive/pino-final-violin-figures.md)
documents the latest metric and archived figures. Regenerate on CPU:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python scripts/render_pino_derivative_comparisons.py --case all
```

Add `--figures distribution` to redraw only the two PDF/PNG violin pairs,
preserving the physical-field images and their receipt. Previous presentation
files are preserved at the manifest's `publication_redraw_archive` and
`compact_redraw_archive` and `title_free_redraw_archive` paths.

Use `--case electropolish2d` or `--case particle_corrosion2d` for one pair of
images. The renderer checks source configs, coordinate/time identities and
original field metrics before deriving the new errors; no training, inference
or solve is performed. Missing external data raises an error. Numerical values
remain readable in the receipt; full field regeneration requires the arrays.

## Nonlocal PINO architecture

Coordinate features initialize the spatial state \(h_0\). On a regular grid,
one layer reads the patch tokens and produces \(h_1\). On a point cloud, each
layer uses a shared query to read the boundary and bulk tokens, then averages
the two messages and updates the state. Its successive outputs from \(h_1\)
to \(h_{N_c}\) run down the right side of the spatial panel. The time decoder takes
the last state and supplies the field for the time JVP and nonlocal stencil.

The lower-right count on each stack gives its depth.
The [layer counts by case](../website/content/architecture.md#layer-counts-by-case)
identify the selected settings for all five models. Field illustrations are schematic.
[Paper PDF](pino-architecture/pino_master_figure.pdf) ·
[PNG preview](pino-architecture/pino_master_figure.png) ·
[Website SVG](../website/architecture.svg).

The [specification](../artifacts/pino_master_figure.json) records the geometry,
palette and font. The [validation record](../artifacts/pino_master_figure_validation.json)
covers the vector exports and editable labels. To redraw the figure from the
repository root, run

```bash
.venv/bin/python -m scripts.render_pino_master_figure --spec artifacts/pino_master_figure.json
PYTHONPATH=/tmp/pino-pdf-audit .venv/bin/python -m scripts.validate_pino_master_figure \
  --spec artifacts/pino_master_figure.json --output artifacts/pino_master_figure_validation.json
```

The renderer writes the three shared exports directly. Validation uses
PyMuPDF, installed under the module path shown on the study host.

## Publication main figures

The [current figure index](pino-case-coverage/README.md) identifies the
paired displays in each example README and website chapter. The first ranked
170 mm PDF/PNG collection is retained in [pino-main](pino-main/README.md),
with its [publication manifest](../artifacts/pino_main_figures.json). The older `pino/` entries above remain
historical galleries with their original selections and reference conventions.
The separate10-file publication budget is9MiB, each file below2MiB; raw fields,
meshes and weights remain external. See the collection README for regeneration.

## Parameter-study figures

The [Case II horizon sensitivity figure](pino-studies/electropolish-horizon/case_ii_sensitivity.pdf)
compares six horizon ratios on three training grids for electropolishing.
Each model used seed 42 and 10,000 updates. The violins show variation
across the same 64 held-out profiles. The two tables use relative errors
as fractions and `inverse_h` denotes the reciprocal training grid spacing.

[Preview](pino-studies/electropolish-horizon/case_ii_sensitivity.png) ·
[LaTeX](pino-studies/electropolish-horizon/sensitivity.tex) ·
[18 settings](pino-studies/electropolish-horizon/sensitivity.csv) ·
[1,152 profile scores](pino-studies/electropolish-horizon/scores.csv) ·
[Protocol and reproduction](../docs/tasks/archive/horizon-complete.md)

`pino-studies/` retains the approved Electropolish cost–error result:
[PNG preview](pino-studies/electropolish2d_cost_error.png) and
[editable PDF](pino-studies/electropolish2d_cost_error.pdf). These two files total
118,285 bytes and are exact copies of the inspected final exports. Other study
variants, weights and raw arrays remain external.

The figure shows three particle counts (5,151 / 11,476 / 20,301), each at
four horizon ratios (1.5 / 2 / 2.5 / 3). Every point uses final 10,000-step
weights and mean channel-averaged space-time relative L2 on 64 shared local-FD
test inputs. Colors are NPG C0/C1/C2; circle sizes identify the ratios.
The horizontal axis includes the full cold training process, excluding
independent evaluation. Lines connect parameter settings, not training steps.

[Copy provenance](../artifacts/electropolish_cost_error_readme.json) records
the external sources, repository destinations, sizes and plotting receipt.
Regenerate the external exports using the original explicit specification,
then copy its PNG/PDF to the destinations in that record:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m scripts.render_electropolish_cost_error_compact \
  --spec artifacts/electropolish_cost_error_three_curves.json
```


## Channel FEM PINO comparison

`pino-studies/channel_nsch2d_fem_convergence.{png,pdf}` contains all41actual
500-step development records, solid raw traces and log-error LOWESS trends.
Shading shows approximate pointwise95%trend intervals from circular-block
residual bootstrap (span0.22,block4,2,000replicates). These are conditional
trend-model intervals, not multi-seed/cohort uncertainty; see the case caption.
The matching
`channel_nsch2d_fem_distribution.{png,pdf}` contains all three reserved-geometry
final errors as requested log-error KDE violins with quartiles. Scott bandwidth,
three-bandwidth tails and equal maximum widths are recorded; N=3 is explicitly
a small-cohort descriptive display, not population-density evidence.
Four panels separate phase, vector velocity, pressure and chemical potential.
Both use raw relative error ratios and automatic log limits, 170 × 54 mm,
editable embedded Helvetica 6–7 pt, and NPG C0/C2 method colors.

These four selected files have a separate 512 KiB combined budget and 1 MiB
per-file ceiling. Raw fields, weights, edit probes and fonts stay external.
The [publication manifest](../artifacts/channel_fem_comparison_publication.json)
provides exact bytes and shared README/site paths; the
[reproduction record](../artifacts/channel_fem_comparison_figures.json) includes
the CPU-only command, direct inputs, all plotted values and font checks.

The [original temporal wall clocks](../artifacts/pino_time_fusion_wall_clock.json)
record the launch-to-exit timing for the earlier temporal comparisons.

## Online Spinodal independent FEM64 figures

The [three PDF/PNG pairs](pino-spinodal-online/README.md) cover the independent
FEM and PINO phase fields, the paired errors on all 64 new geometries and two
native training monitors. The rolling PINO averaged 4.6871% phase error against
FEM (44/64 below 5%, worst 11.9636%). A separate comparison on six reserved
geometries found that the compact graph reduced the direct nonlocal solver's
mean FEM gap from 31.73% to 2.07%.
[Direct solver and refinement results](../docs/tasks/archive/spinodal-spatial-only-bdf.md#compact-direct-controls).

The six files total 1,278,273 bytes, with a separate 2 MiB collection budget
and 1 MiB limit per file. The [publication manifest](../artifacts/spinodal_online_publication.json)
records the cohort, settings, numerical sources, font checks and file hashes.
`scripts/publish_spinodal_online.py` recomputes the errors and copies the
approved figures. The site build verifies the statistics and hashes.
