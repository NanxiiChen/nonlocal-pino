# Phase evolution and test-set coverage

Each main figure shows the predicted phase on three geometries at five times.
The rows are the first, lower-middle and last actual samples after sorting by
full space-time relative phase error, with ties broken by sample ID. This
gives ranks 1, 12 and 24 for channel flow and 1, 32 and 64 for the other cases. The score for each sample is the
Euclidean norm of its complete prediction error divided by the norm of its
reference phase on the same evaluation points and times.

| Case and main figure | Best / middle / worst sample | Multi-sample physical comparison | Reference |
|---|---|---|---|
| [Ice melting](../pino-main/icemelting3d.pdf) | 52 / 33 / 56 | [64 solid volume fraction histories](icemelting3d-solid-fraction.pdf) · [data](icemelting3d-solid-fraction.csv) | Time-refined native nonlocal solver |
| [Electropolish](../pino-main/electropolish2d.pdf) | 30 / 5 / 56 | [64 roughness and recession histories](electropolish2d-interface-evolution.pdf) · [data](electropolish2d-interface-evolution.csv) | Independent local finite differences (FD101) |
| [Confined Spinodal](spinodal-evolution.pdf) | 2000060 / 2000031 / 2000055 | [24 terminal phase fields](spinodal-terminal24.pdf) · [IDs](spinodal-terminal24.csv) | Independent local FEM |
| [Two-phase channel flow](channel-ranked24.pdf) | 05 / 23 / 04 | [24 PINO fields with FEM interfaces at mid-channel passage](channel-midpass24-fem-overlay.pdf) · [sample data](channel-midpass24-fem-overlay.csv) | Independent local mixed FEM on 24 held-out geometries |
| [Ceramic-particle corrosion](ceramic-evolution.pdf) | 50 / 40 / 30 | [24 terminal fronts](../ceramic-full64/ceramic_fronts24.pdf) · [IDs](../ceramic-full64/front_selection.csv) | Independent local FEM |

![Overall distribution of full-trajectory phase error](phase-error-violins.png)

The five violins summarize 24 held-out channels and 64 geometries each for
Melting, Electropolish, Spinodal and Ceramic. Each density is estimated in
log10(error) with Scott bandwidth and three-bandwidth tails. Solid lines
give the sample medians and dashed lines give the quartiles. In the combined
CSV, the channel rows use the original draw ID as `sample_id`. Both channel
CSVs pair each figure label (`sample_number`) with its `draw_id`.
[Editable PDF](phase-error-violins.pdf) · [280 individual errors with case and sample ID](phase-error-violins.csv) ·
[Quartiles and smoothing parameters](phase-error-violins.json).

## Reading the pairs

- **Ice melting and Electropolish.** Both show 0, 1.25, 2.5, 3.75 and 5 s. Melting ranks the full 3D volume on five evaluation times. Electropolish ranks all 21 evaluation times. Their test IDs span 2–65 and 0–63 respectively. [Melting checkpoint and checks](icemelting3d-phase-errors.json) · [Electropolish checkpoint and checks](electropolish2d-phase-errors.json).
- **Physical trajectory comparisons.** Melting counts positive-phase nodes on the same 128³ full-volume grid in the PINO and native direct solution at all five evaluation times. Electropolish follows all 64 phase-0.5 interfaces on the 101-point lateral grid across 21 times. RMS height around the mean measures interface roughness, while mean recession measures material removal. [Melting settings](icemelting3d-solid-fraction.json) · [Electropolish settings](electropolish2d-interface-evolution.json).
- **Spinodal.** All plots use the rolling 34k checkpoint evaluated on 64 geometries held out from training and checkpoint selection. The five times are 0, 0.75, 1.5, 2.25 and 3. The 24 panels use equally spaced ordinal positions across the sorted test IDs and show the terminal predicted centroid phase on the true triangles with the same ±0.9 scale. [FEM and checkpoint provenance](../../artifacts/spinodal_online_publication.json).
- **Channel.** Both figures label the 24 random geometries Sample 01–24 in their original draw order. Their archived draw IDs are 3–26, following the earlier control draws 0–2. All 24 draws were fixed before their FEM fields were computed. The main figure ranks full trajectories at 3,840 points and 13 times, and shows 0, 1.5, 3, 4.5 and 6. The 24-panel companion uses the same time, 4, for every draw. That time was selected using the original three geometries and then fixed. The background shows the frozen PINO phase and the line traces the zero of the local FEM phase. [Checkpoint, timing and ranks](channel-ranked24.json) · [Overlay sources and refinement](channel-midpass24-fem-overlay.json) · [PDF contour verification](channel-midpass24-fem-overlay-validation.json) · [Original three centroid trajectories](channel-centroids.csv).
- **Ceramic.** The main figure uses the Nonlocal PINO from the three-method 20k FEM comparison. It shows 0, 70, 175, 280 and 350 s. Ranking uses all 11 saved times. The companion overlays its final front with the FEM front for six samples in each of four particle-spacing groups. Selection uses geometry alone, before inspecting errors. [Checkpoint and rank receipt](ceramic-evolution.json) · [Full 64-case report](../ceramic-full64/README.md).

## Channel reference cost

For each new geometry, the independent mixed FEM integrates through time 6 at
three resolutions. The spatial control compares 64 × 24 and 96 × 36 meshes
at time step 0.025. The temporal control compares steps 0.05 and 0.025 on
the 96 × 36 mesh. The plotted interface comes from the 96 × 36 mesh at
step 0.025, sampled at the same physical points as the PINO field. The
reference receipt records solver seconds and the maximum refinement error
over the saved frames on both physical query sets, per geometry.
[Draws and training-input duplicate checks](channel-test-extension.json) ·
[Measured FEM costs and refinements](channel-midpass24-fem-overlay.json).

The 72 solves and reference checks took **58.0 minutes** elapsed on
16 CPU workers. The three solver timers summed to 36.3–38.9
minutes per geometry at that concurrency. Across all 24 geometries, the
largest phase differences over the saved frames and both query sets were
0.740% for mesh refinement and 1.356% for time refinement.
The PINO mean relative phase error was 2.228% at time 4 and 1.702%
over the complete trajectory, averaging the per-geometry ratios.
[All 24 ranks and frame errors](channel-ranked24.csv).

## Reproduction

Run from the repository root in the project's plotting environment. The field
checks read the archived predictions and numerical references on the study
server. The overall violin plot can be redrawn directly from the
repository data on CPU. The solid-fraction figure also redraws directly from its CSV. Its JSON record
includes the commands for full-volume inference with the frozen model.

```bash
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:src:scripts:/tmp/pino-pdf-audit
.venv/bin/python -m scripts.plan_channel_test_extension --count 24 --output assets/pino-case-coverage/channel-test-extension.json
.venv/bin/python -m scripts.render_melting_solid_fraction --assets assets/pino-case-coverage
.venv/bin/python -m scripts.render_electropolish_interface_evolution --manifest artifacts/pino_main_figures.json \
  --output assets/pino-case-coverage --font /root/.local/share/fonts/pino/Helvetica.ttf
.venv/bin/python -m scripts.render_spinodal_coverage --publication artifacts/spinodal_online_publication.json \
  --output assets/pino-case-coverage --font /root/.local/share/fonts/pino/Helvetica.ttf
channel_models=/root/autodl-tmp/tf-logs/pino-physical-companions-20261201
channel_fem=/root/autodl-tmp/data/channel_nsch2d/midpass24-fem-20261201
coverage=assets/pino-case-coverage
JAX_PLATFORMS=cpu .venv/bin/python -m scripts.render_channel_prediction_extension --predict \
  --archive "$channel_models/channel-midpass24-predictions.npz" --output "$coverage"
JAX_PLATFORMS=cpu .venv/bin/python -m scripts.render_channel_ranked24 predict \
  --archive "$channel_models/channel-ranked24-trajectories.npz" \
  --replay-archive "$channel_models/channel-midpass24-predictions.npz"
(
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate fenicsenv
  python -m scripts.run_channel_overlay_references --plan "$coverage/channel-test-extension.json" \
    --root "$channel_fem" --workers 16
)
.venv/bin/python -m scripts.render_channel_midpass_fem_overlay --reference-root "$channel_fem" \
  --archive "$channel_models/channel-midpass24-predictions.npz" --output "$coverage"
.venv/bin/python -m scripts.check_channel_midpass_overlay --fem-root "$channel_fem" \
  --pdf "$coverage/channel-midpass24-fem-overlay.pdf" \
  --output "$coverage/channel-midpass24-fem-overlay-validation.json"
.venv/bin/python -m scripts.render_channel_ranked24 render --reference-root "$channel_fem" \
  --archive "$channel_models/channel-ranked24-trajectories.npz" --output "$coverage"
.venv/bin/python -m scripts.render_case_phase_violins --output "$coverage"
.venv/bin/python -m scripts.render_ceramic_matched_gallery --output assets/pino-case-coverage
```

The plotting environment uses PyMuPDF for PDF checks. The server copy is on
the module path shown above. The original Melting and Electropolish main figures have their
[own source and render commands](../pino-main/README.md). The Ceramic 24-front
companion has a [separate reproduction record](../ceramic-full64/REPRODUCE.md).
