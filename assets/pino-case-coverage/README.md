# Phase evolution and test-set coverage

Each main figure shows the predicted phase on three geometries at five times.
The rows are the first, lower-middle and last actual samples after sorting by
full space-time relative phase error, with ties broken by sample ID. This
gives ranks 1, 32 and 64 for each of the five cases. The score for each sample is the
Euclidean norm of its complete prediction error divided by the norm of its
reference phase on the same evaluation points and times.

| Case and main figure | Best / middle / worst sample | Multi-sample physical comparison | Reference |
|---|---|---|---|
| [Ice melting](../pino-main/icemelting3d.pdf) | 52 / 33 / 56 | [64 solid volume fraction histories](icemelting3d-solid-fraction.pdf) · [data](icemelting3d-solid-fraction.csv) | Time-refined native nonlocal solver |
| [Electropolish](../pino-main/electropolish2d.pdf) | 30 / 5 / 56 | [64 roughness and recession histories](electropolish2d-interface-evolution.pdf) · [data](electropolish2d-interface-evolution.csv) | Independent local finite differences (FD101) |
| [Confined Spinodal](spinodal-evolution.pdf) | 2000060 / 2000031 / 2000055 | [Terminal phase fields for 24 of 64 geometries, evenly spaced in draw-ID order](spinodal-terminal24.pdf) · [IDs](spinodal-terminal24.csv) | Independent local FEM |
| [Two-phase channel flow](channel-ranked64.pdf) | 05 / 39 / 04 | [Mid-channel PINO fields with FEM interfaces for the first 24 of 64 channels](channel-midpass24-fem-overlay.pdf) · [sample data](channel-midpass24-fem-overlay.csv) | Independent local mixed FEM on 64 held-out geometries |
| [Ceramic-particle corrosion](ceramic-evolution.pdf) | 50 / 40 / 30 | [Terminal fronts for 24 of 64 geometries, six per particle-spacing group](../ceramic-full64/ceramic_fronts24.pdf) · [IDs](../ceramic-full64/front_selection.csv) | Independent local FEM |

![Overall distribution of full-trajectory phase error](phase-error-violins.png)

Each violin summarizes 64 held-out geometries. Each density is estimated in
log10(error) with Scott bandwidth and three-bandwidth tails. Solid lines
give the sample medians and dashed lines give the quartiles. In the combined
CSV, the channel rows use the original draw ID as `sample_id`. The full ranking and the
24-panel companion CSVs pair each figure label (`sample_number`) with its `draw_id`.
[Editable PDF](phase-error-violins.pdf) · [320 individual errors with case and sample ID](phase-error-violins.csv) ·
[Quartiles and smoothing parameters](phase-error-violins.json).

## Reading the pairs

- **Ice melting and Electropolish.** Both show 0, 1.25, 2.5, 3.75 and 5 s. Melting ranks the full 3D volume on five evaluation times. Electropolish ranks all 21 evaluation times. Their test IDs span 2–65 and 0–63 respectively. [Melting checkpoint and checks](icemelting3d-phase-errors.json) · [Electropolish checkpoint and checks](electropolish2d-phase-errors.json).
- **Physical trajectory comparisons.** Melting counts positive-phase nodes on the same 128³ full-volume grid in the PINO and native direct solution at all five evaluation times. Electropolish follows all 64 phase-0.5 interfaces on the 101-point lateral grid across 21 times. RMS height around the mean measures interface roughness, while mean recession measures material removal. [Melting settings](icemelting3d-solid-fraction.json) · [Electropolish settings](electropolish2d-interface-evolution.json).
- **Spinodal.** All plots use the rolling 34k checkpoint evaluated on 64 geometries held out from training and checkpoint selection. The five times are 0, 0.75, 1.5, 2.25 and 3. The 24 panels use equally spaced ordinal positions across the sorted test IDs and show the terminal predicted centroid phase on the true triangles with the same ±0.9 scale. [FEM and checkpoint provenance](../../artifacts/spinodal_online_publication.json).
- **Channel.** The main figure ranks all 64 full trajectories at 3,840 points and 13 times, with five frames shown at 0, 1.5, 3, 4.5 and 6. Samples 01–64 correspond to draw IDs 3–66. The passage gallery shows the first 24 in draw order, using the frozen PINO phase and the independent fine FEM zero-phase contour for each geometry. The common time \(t=4\) was selected using the earlier three FEM controls. The full 64-case mean error at that time is 2.2252%, and the 24 pictured cases average 2.2281%. [Checkpoint and ranks](channel-ranked64.json) · [All 64 full-trajectory and frame errors](channel-ranked64.csv) · [Overlay sources](channel-midpass24-fem-overlay.json) · [Contour verification](channel-midpass24-fem-overlay-validation.json) · [Original three centroid trajectories](channel-centroids.csv).
- **Ceramic.** The main figure uses the Nonlocal PINO from the three-method 20k FEM comparison. It shows 0, 70, 175, 280 and 350 s. Ranking uses all 11 saved times. The companion overlays its final front with the FEM front for six samples in each of four particle-spacing groups. Selection uses geometry alone, before inspecting errors. [Checkpoint and rank receipt](ceramic-evolution.json) · [Full 64-case report](../ceramic-full64/README.md).

The three-method comparison uses the same 64 channels to score the final Nonlocal, Local AD and FEM PINOs on phase, velocity, pressure and chemical potential. [Four-field distributions](../pino-studies/channel_nsch2d_three_method_distribution64.pdf) · [Paired scores by geometry (CSV)](../pino-studies/channel_nsch2d_three_method_distribution64.csv) · [Independent verification](../../artifacts/channel_three_method64_validation.json).

## Channel reference cost

For each new geometry, the independent mixed FEM integrates through time 6 at
three resolutions. The spatial control compares 64 × 24 and 96 × 36 meshes
at time step 0.025. The temporal control compares steps 0.05 and 0.025 on
the 96 × 36 mesh. The plotted interface comes from the 96 × 36 mesh at
step 0.025, sampled at the same physical points as the PINO field. The
reference receipt records solver seconds and the maximum refinement error
over the saved frames on both physical query sets, per geometry.
[Frozen 64 draws](channel-test64.json) · [Independent overlap and refinement checks](channel-heldout64-validation.json).

The first 24 geometries required 72 solves in **58.0 minutes**. The extension
reused these references and added 120 solves for the remaining 40 geometries
in **74.5 minutes**, both batches using 16 CPU workers. The largest phase
differences across all 64 geometries, saved frames and both query sets were
0.7400% for mesh refinement and 1.4127% for time refinement. The frozen PINO
averages 1.7016% full-trajectory error on the original 24 and 1.7267% on the
additional 40. On all 64, the mean is 1.7173% and the median is 1.6175%.
[Original 24-case scores](channel-ranked24.csv) · [Full 64-case scores](channel-ranked64.csv).

## Reproduction

Run from the repository root. The violin plot can be redrawn from the five
checked-in error tables on CPU. The main channel figure and the contour
checks use the archived PINO and FEM fields on the study server. These
commands write the channel outputs and the violin to a separate directory.

```bash
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:src:scripts:/tmp/pino-pdf-audit
coverage=assets/pino-case-coverage
channel_fem=/root/autodl-tmp/data/channel_nsch2d/heldout64-20261202
channel_archive=/root/autodl-tmp/tf-logs/channel-heldout64-20261202/channel-ranked64-trajectories.npz
channel_output=$(mktemp -d)
.venv/bin/python -m scripts.render_case_phase_violins \
  --channel64 "$coverage/channel-ranked64.csv" --output "$channel_output"
.venv/bin/python -m scripts.render_channel_ranked24 render \
  --plan "$coverage/channel-test64.json" --archive "$channel_archive" \
  --reference-root "$channel_fem" --output "$channel_output"
.venv/bin/python -m scripts.check_channel_heldout64 --coverage "$coverage" \
  --ranked-dir "$channel_output" --output "$channel_output/channel-heldout64-validation.json"
```

To recompute the additional 40 trajectories and their FEM references, start
from the original 24-case archives. The geometry plan fixes the draw sequence
and the frozen checkpoint before inference. The following commands use the
same shell variables as above and a fresh output directory. Pass the new
prediction archive and FEM directory to the render command above to rank
these reruns.

```bash
channel_models24=/root/autodl-tmp/tf-logs/pino-physical-companions-20261201
channel_fem24=/root/autodl-tmp/data/channel_nsch2d/midpass24-fem-20261201
channel_rerun=$(mktemp -d)
.venv/bin/python -m scripts.plan_channel_test_extension --count 64 --output "$channel_rerun/plan.json"
cmp "$channel_rerun/plan.json" "$coverage/channel-test64.json"
JAX_PLATFORMS=cpu .venv/bin/python -m scripts.render_channel_ranked24 extend \
  --plan "$coverage/channel-test64.json" --base-archive "$channel_models24/channel-ranked24-trajectories.npz" \
  --archive "$channel_rerun/channel-ranked64-trajectories.npz"
(
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate fenicsenv
  python -m scripts.run_channel_overlay_references --plan "$coverage/channel-test64.json" \
    --reuse-root "$channel_fem24" --root "$channel_rerun/fem" --workers 16
)
```

The 24-panel passage companion redraws from the frozen prefix.

```bash
.venv/bin/python -m scripts.render_channel_midpass_fem_overlay --reference-root "$channel_fem24" \
  --archive "$channel_models24/channel-midpass24-predictions.npz" --output "$channel_output"
.venv/bin/python -m scripts.check_channel_midpass_overlay --fem-root "$channel_fem24" \
  --pdf "$channel_output/channel-midpass24-fem-overlay.pdf" \
  --output "$channel_output/channel-midpass24-fem-overlay-validation.json"
```

Other physical companions can be reproduced with their original settings.

```bash
.venv/bin/python -m scripts.render_melting_solid_fraction --assets assets/pino-case-coverage
.venv/bin/python -m scripts.render_electropolish_interface_evolution --manifest artifacts/pino_main_figures.json \
  --output assets/pino-case-coverage --font /root/.local/share/fonts/pino/Helvetica.ttf
.venv/bin/python -m scripts.render_spinodal_coverage --publication artifacts/spinodal_online_publication.json \
  --output assets/pino-case-coverage --font /root/.local/share/fonts/pino/Helvetica.ttf
.venv/bin/python -m scripts.render_ceramic_matched_gallery --output assets/pino-case-coverage
```

The plotting environment uses PyMuPDF for PDF checks. The server copy is on
the module path shown above. The original Melting and Electropolish main figures have their
[own source and render commands](../pino-main/README.md). The Ceramic 24-front
companion has a [separate reproduction record](../ceramic-full64/REPRODUCE.md).
