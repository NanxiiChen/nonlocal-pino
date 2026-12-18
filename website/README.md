# Nonlocal PINO technical report

The site presents the five principal physics-only PINO cases in a technical
report layout. It includes an overview, architecture, spatial calculus and
training chapters, and a chapter for each case. Case chapters follow the same
sequence from setup and derivation to field results, comparison and reproduction.

Read the [published technical report](https://nanxiichen.github.io/nonlocal-pino/).

## Build and preview locally

Run from the repository root with Node.js 22 or newer.

~~~bash
npm --prefix website ci
npm --prefix website run build
python3 -m http.server 8000 --bind 127.0.0.1 --directory website/dist
~~~

Open [the local site](http://127.0.0.1:8000/) while the server is running. The
generated entry point is `website/dist/index.html`, which can also be opened
directly in a browser. The generated HTML, stylesheet, figures and KaTeX fonts
are self-contained. Repository source links require access to the repository.

## Edit the report

- Edit the English Markdown in [content/](content/). Write inline LaTeX as
  `\(...\)` and place `$$` on separate lines around display equations. Use
  `aligned` inside a display block for multiple equation rows.
- Edit chapter order or shared navigation in [build.mjs](build.mjs) and styles
  in [report.css](report.css). Second-level Markdown headings populate the
  in-page contents.
- Reuse the [publication main figures](../assets/pino-main/README.md). The builder
  reads [the shared manifest](../artifacts/pino_main_figures.json), checks the
  approved file sizes and copies the same five PNG/PDF pairs used by the example
  READMEs. Manifest v2 records direct sources and validates the three ranked
  samples and cohort size. Galleries show best, lower-median and worst phase-only
  full-space-time errors; captions distinguish these rankings from per-frame
  labels. Each chapter links its editable PDF. Setup SVGs and the two method
  diagrams are copied separately; historical `assets/pino/` galleries are not
  used by the report. Update the chapter's caption and image dimensions when
  changing samples, layout, model or reference. Numerical parameters and data
  preparation remain documented with the example sources.
- The overview and architecture chapter share the full-width architecture
  schematic, with a scrollable view on narrow screens. Each links to the
  paper PDF and the SVG. The project README displays the same PNG.
  [Source, exports and reproduction](../assets/README.md#nonlocal-pino-architecture).
- The ceramic chapter additionally displays the approved three-method final-error
  distribution from `assets/pino-studies/`, shared with the example README.
  [Its publication manifest](../artifacts/ceramic_fem_comparison_publication.json)
  records exact model/configuration inputs and PNG/PDF sizes; the builder checks
  and copies only this pair. Figure and manifest changes trigger Pages deployment.
- Table 1, the featured main galleries and both cross-case phase distributions
  share the selected Nonlocal checkpoints. The builder checks the table and
  all 320 shared scores. The previews, editable PDFs and scores come from
  [spatial-method-phase-errors](../assets/pino-studies/spatial-method-phase-errors/).
- The current ceramic default and its final64 validation are recorded separately
  in [the execution receipt](../artifacts/ceramic_execution_validation.json).
  The overview table reports the featured benchmark checkpoint. The case
  chapter links training instructions and the execution default separately.
  Historical comparisons retain their own checkpoint and evaluation labels.

The two-phase chapter features the natural scalar no-flux model on 64 held-out channels. It ranks phase trajectories, shows the first 24 channels at mid-passage and compares all four fields with the explicit-Neumann control, local AD PINO and FEM PINO. The [paired training record](../artifacts/channel_natural_neumann20k.json) and [original reference audit](../assets/pino-case-coverage/channel-heldout64-validation.json) identify the checkpoint and common FEM cohort. The archived [three-method evaluation](../artifacts/channel_three_method64.json) supplies the explicit-Neumann, AD and FEM PINO control scores.

The website builder checks the field and comparison manifests in [channel-natural64](../assets/channel-natural64/), the 64 phase rankings, the paired field scores and the five-case distribution before copying the figures. The [field renderer](../scripts/render_channel_natural_fields.py) reads the archived predictions and FEM fields. The [comparison renderer](../scripts/render_channel_natural_comparisons.py) combines the matched development traces and held-out scores. Both run without retraining.

The ceramic chapter also shares the selected temporal-control convergence and
distribution PDF/PNG pairs with its README. The temporal manifest validates
20k/500-step records for Ceramic and the recorded Electropolish checkpoints.
The current Melting figures show phase errors against local FD at the five
saved physical times, the pooled distributions and measured cold training
times. [Melting figure sources](../artifacts/melting_fd_ablation_figures.json).

KaTeX renders standard LaTeX expressions at build time to HTML and MathML.

## Training library comparison

The overview, Electropolish and Ice melting chapters share the
[unfilled comparison and exact-size scores](../assets/pino-library-size/README.md).
To reproduce the paired PNG and editable PDF from the public CSV in the
[plotting environment](../docs/PLOTTING_GUIDELINES.md), run from the root

~~~bash
python -m scripts.render_training_library --output reports/electro_ice_budget
~~~

The build checks the three public files against the reviewed hashes in
`build.mjs`. Keep those hashes in sync when updating the figure or CSV.

## Other study figures

The overview and Electropolish chapter share the
[horizon and grid spacing study](../assets/pino-studies/electropolish-horizon/).
The build checks the approved PNG, PDF, 18-setting summary and 1,152
profile scores against their hashes in `build.mjs`. The
[study record](../docs/tasks/archive/horizon-complete.md) describes the
10,000-update two-channel metric and reproduction steps.

The Electropolish and Ceramic chapters each display a fixed-library study with
its own training budget, rolling controls and 64-case evaluation. The build
checks their published manifests and copies the corresponding PNG/PDF pairs.
The two chapters also use the optimized time-JVP architecture comparisons.
The Electro, Melting and Ceramic time-derivative studies retain their own
cohorts, metrics and training costs.

The overview and the Melting and Ceramic chapters share the log-time
[full-grid figure](../assets/pino-full-grid/melting_ceramic_full_grid_time_log.pdf).
Its [ice scores](../artifacts/melting_full_grid_time_figure.json) and
[ceramic scores](../artifacts/ceramic_full_grid_time_figure.json) contain the
per-case errors and cold training times. To reproduce the figure from the
repository root, use the [plotting environment](../docs/PLOTTING_GUIDELINES.md)
and run

~~~bash
python -m scripts.render_melting_ceramic_time --integrated --log-time \
  --output reports/melting_ceramic_full_grid_time_log
~~~

The generated site loads its math fonts locally. [KaTeX API](https://katex.org/docs/api)

## Publishing

The [Pages workflow](../.github/workflows/pages.yml) runs the locked install
and build on changes to the site sources, publication main figures, their shared
manifest, architecture master assets, setup SVGs or workflow on `main`. It can
also be dispatched manually from `main`. The deploy job publishes
`website/dist/` to the `github-pages` environment. The report's links and
assets use relative paths so the same build works under a project subpath.

## Current online Spinodal result

The Spinodal chapter and overview feature the frozen width384 online
coarse/fine JVP model on64new independent FEM geometries. Its3shared PDF/PNG
pairs live in `assets/pino-spinodal-online/`; the separate2MiBcollection and
per-file1MiBlimits do not alter earlier publication budgets. The builder's
`spinodal-publication.mjs` checks all64raw scalar errors, paired statistics,
reference gates, model identity and asset byte hashes using
`artifacts/spinodal_online_publication.json`. The eight-case native gallery is labeled historical. The chapter links to the original 50k comparison in the archive.

The current mean4.6871%does not imply every geometry is below5%;20/64exceed
that value. The paired mean gain is uncertain. Case text, README and overview
retain these limits and the unchanged-prior generalization scope.
