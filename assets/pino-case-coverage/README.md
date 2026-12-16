# Phase evolution and test-set coverage

Each main figure shows the predicted phase on three geometries at five times.
The rows are the first, lower-middle and last actual samples after sorting by
full space-time relative phase error, with ties broken by sample ID. This
gives ranks 1, 32 and 64 for each of the five cases. The score for each sample is the
Euclidean norm of its complete prediction error divided by the norm of its
reference phase on the same evaluation points and times.

| Case and main figure | Best / middle / worst sample | Multi-sample physical comparison | Reference |
|---|---|---|---|
| [Ice melting](../pino-main/icemelting3d.pdf) | 57 / 19 / 56 | [64 solid volume fraction histories](icemelting3d-solid-fraction.pdf) · [24 terminal fields](icemelting3d-terminal24.pdf) · [IDs and FD states](icemelting3d-terminal24.csv) · [data](icemelting3d-solid-fraction.csv) | Independent local FD128 |
| [Electropolish](../pino-main/electropolish2d.pdf) | 39 / 24 / 56 | [24 terminal fields](electropolish2d-terminal24.pdf) · [IDs](electropolish2d-terminal24.csv) · [64 roughness and recession histories](electropolish2d-interface-evolution.pdf) · [data](electropolish2d-interface-evolution.csv) | Independent local finite differences (FD101) |
| [Confined Spinodal](spinodal-evolution.pdf) | 2000060 / 2000031 / 2000055 | [Terminal phase fields for 24 of 64 geometries, evenly spaced in draw-ID order](spinodal-terminal24.pdf) · [IDs](spinodal-terminal24.csv) | Independent local FEM |
| [Two-phase channel flow](../channel-natural64/channel-natural-ranked64.pdf) | 13 / 62 / 54 | [Mid-channel PINO fields with FEM interfaces for the first 24 of 64 channels](../channel-natural64/channel-natural-midpass24.pdf) · [sample data](../channel-natural64/channel-natural-fields.json) | Independent local mixed FEM on 64 held-out geometries |
| [Ceramic-particle corrosion](ceramic-evolution.pdf) | 9 / 60 / 30 | [Terminal fields and FEM fronts on 24 random geometries](../ceramic-full64/ceramic_fronts24.pdf) · [IDs](../ceramic-full64/front_samples.csv) | Independent local FEM |

![Overall distribution of full-trajectory phase error](../pino-studies/spatial-method-phase-errors/phase-error-violins.png)

Each violin summarizes 64 test inputs. Each density is estimated in
log10(error) with Scott bandwidth and three-bandwidth tails. Solid lines
give the sample medians and dashed lines give the quartiles. Each distribution
uses the checkpoint featured in the corresponding main gallery. In the
combined CSV, channel rows use the original draw ID as `sample_id`. The channel
ranking CSV pairs each figure label (`sample_number`) with its `draw_id`.
[Editable PDF](../pino-studies/spatial-method-phase-errors/phase-error-violins.pdf) · [320 individual errors with case and sample ID](../pino-studies/spatial-method-phase-errors/phase-error-violins.csv) ·
[Checkpoint and benchmark provenance](../../artifacts/pino_best_nonlocal_table_main.json).

## Reading the pairs

Each gallery numbers its 24 panels from Sample 1 in reading order. These
numbers identify positions within that gallery. Follow its CSV or JSON
link to recover the original test IDs. Color shows the predicted phase
and dashed contours show the independent local solution. The contour
level is 0.5 for Electropolish and Ceramic and zero for the other cases.

The relative L² error under each sample uses the entire spatial evaluation
grid at the time shown, with equal weight per point. The denominator is the
norm of the local reference phase on that grid. Ice melting evaluates the
24³ volume even when the figure shows an enlarged slice. Electropolish uses
101 × 51 nodes, Spinodal uses the original triangle centroids, Two-phase
flow uses 3,840 channel queries and Ceramic uses the material mesh nodes.
The linked sample tables and channel record retain the unrounded ratios.

- **Ice melting and Electropolish.** Both show 0, 1.25, 2.5, 3.75 and 5 s. Melting ranks the 10k continuous-JVP checkpoint on the 24³ volume diagnostics against local FD128 at five evaluation times. Electropolish ranks the 15k decoder-FiLM checkpoint with full time JVP against local FD101 at all 21 evaluation times. Their test IDs span 2–65 and 0–63 respectively. [Featured checkpoints and ranking checks](../../artifacts/pino_best_nonlocal_table_main.json).
- **Physical trajectory comparisons.** Both physical comparisons and their per-sample error tables use the featured weights above. Melting counts positive-phase nodes on the same 128³ full-volume grid in the PINO and local FD128 solution at all five evaluation times. Electropolish follows all 64 phase-0.5 interfaces on the 101-point lateral grid across 21 times. RMS height around the mean measures interface roughness, while mean recession measures material removal. [Melting solid fraction](icemelting3d-solid-fraction.json) · [Melting terminal interfaces](icemelting3d-terminal24.json) · [Electropolish interface histories](electropolish2d-interface-evolution.json) · [Melting phase errors](icemelting3d-phase-errors.json) · [Electropolish phase errors](electropolish2d-phase-errors.json).
- **Spinodal.** The Best, Middle and Worst rows show the rolling 34k PINO on the 1st, 32nd and 64th ranked held-out geometries at times 0, 0.75, 1.5, 2.25 and 3. The companion shows the terminal predicted phase on 24 geometries evenly spaced in sorted draw-ID order. Both figures color each mesh triangle by its centroid prediction on a fixed scale from −1 to 1. Both figures overlay the FEM zero contour as a dashed line. For display, each vertex takes the area-weighted mean of its incident FEM centroid values. Linear interpolation follows the original triangles around the holes. All errors use the original centroid samples. [FEM and checkpoint provenance](../../artifacts/spinodal_online_publication.json).
- **Channel.** The natural scalar no-flux model is ranked on all 64 trajectories at 3,840 points and 13 times. Five frames are shown at 0, 1.5, 3, 4.5 and 6. Samples 1–64 correspond to draw IDs 3–66. The passage gallery shows the first 24 in draw order with the independent fine FEM zero-phase contours. The three original FEM controls determined the common display time \(t=4\). Mean phase error at this time is 2.1598% across all 64 channels and 2.1505% on the 24 shown. [Checkpoint, ranks and contour checks](../channel-natural64/channel-natural-fields.json) · [All trajectory and frame errors](../channel-natural64/channel-natural-ranked64.csv).
- **Ceramic.** The main figure uses the 20k Nonlocal PINO trained on a fixed library of 256 geometries. It shows 0, 70, 175, 280 and 350 s, with ranks based on all 11 saved times. The 350 s companion uses the same checkpoint and shows 24 test IDs drawn without replacement from all 64 with NumPy’s default generator (seed 42), in draw order. See the [reproduction steps](../ceramic-full64/REPRODUCE.md). [Featured checkpoint and ranking](../../artifacts/pino_best_nonlocal_table_main.json) · [Earlier ranked gallery](ceramic-evolution.json) · [Full companion report](../ceramic-full64/README.md).

The three-method convergence figure follows the natural scalar no-flux, Local AD and FEM PINOs on one development channel at 41 evaluations. The final distributions give the phase, velocity, pressure and chemical-potential errors against independent FEM on the same 64 held-out channels. [Convergence](../channel-natural64/channel-natural-convergence.pdf) · [Four-field distributions](../channel-natural64/channel-natural-distribution64.pdf) · [Paired scores by geometry](../channel-natural64/channel-natural-distribution64.csv).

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
0.7400% for mesh refinement and 1.4127% for time refinement. The historical explicit-Neumann PINO
averages 1.7016% full-trajectory error on the original 24 and 1.7267% on the
additional 40. On all 64, the mean is 1.7173% and the median is 1.6175%.
[Original 24-case scores](channel-ranked24.csv) · [Full 64-case scores](channel-ranked64.csv).

## Reproduction

To regenerate the current natural scalar no-flux comparisons, use the
[comparison guide](../../docs/PINO_COMPARISON_FIGURES.md#reproduction).
The [field figure record](../channel-natural64/channel-natural-fields.json) gives the gallery command and its inputs.

The following commands reproduce the historical explicit-Neumann channel figures.
Run from the repository root. The historical violin plot uses the archived 320-row CSV for the original
melting and electropolish scores and the other three case tables on CPU. The main channel figure and the contour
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

The Ice melting and Electropolish renderers check the selected checkpoint
paths, SHA-256 values and 64 test IDs against the ranked figures. Use
the saved predictions and the independent FD solutions on the study
server. The following GPU commands recover the missing ice cubes and
the 21-frame electropolish histories from the frozen prediction code.
The ice cache retains slice fields and positive-node counts. The
electropolish terminal fields come directly from the main display bundle.

```bash
export PYTHONPATH=.:src:scripts:/tmp/pino-pdf-audit OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cache=reports/companion-checkpoints
coverage=assets/pino-case-coverage
XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_enable_command_buffer=' \
  .venv/bin/python -B -m scripts.prepare_melting_companions \
  --table artifacts/pino_best_nonlocal_table_main.json --output "$cache/ice"
src=/root/autodl-tmp/tf-logs/electro-core-jvp-20261120-01/source
PYTHONPATH="$src:$src/src:.:scripts:/tmp/pino-pdf-audit" \
  .venv/bin/python -B scripts/render_electropolish_interface_evolution.py --replay \
  --manifest artifacts/pino_main_figures.json --prediction "$cache/electropolish/phase_history.npz" \
  --output "$coverage" --font /root/.local/share/fonts/pino/Helvetica.ttf
```

With those caches available, render the remaining companions on CPU.
To redraw the electropolish histories on CPU, use the last command above
with the project module path and omit `--replay`. The two 64-ID tables
keep the published pooled error in percent and the terminal error as a
ratio. Both scatter plots and all terminal panels show ratios.

```bash
.venv/bin/python -m scripts.render_melting_solid_fraction --assets "$coverage" --recompute
.venv/bin/python -m scripts.render_melting_electropolish_errors --assets "$coverage" --verify-fields
.venv/bin/python -m scripts.render_melting_electropolish_terminal --case icemelting3d --assets "$coverage"
.venv/bin/python -m scripts.render_melting_electropolish_terminal --case electropolish2d --assets "$coverage"
.venv/bin/python -m scripts.render_spinodal_coverage --publication artifacts/spinodal_online_publication.json \
  --output "$coverage" --font /root/.local/share/fonts/pino/Helvetica.ttf
```

To reproduce the earlier Ceramic ranked gallery, use a separate output directory:

```bash
ceramic_historical=$(mktemp -d)
.venv/bin/python -m scripts.render_ceramic_matched_gallery --output "$ceramic_historical"
```

The plotting environment uses PyMuPDF for PDF checks. The server copy is on
the module path shown above. The featured Melting, Electropolish and Ceramic main
figures have a [shared record of sources and reproduction](../../artifacts/pino_best_nonlocal_table_main.json). The Ceramic 24-front
companion has a [separate reproduction record](../ceramic-full64/REPRODUCE.md).
