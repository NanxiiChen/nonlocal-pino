# Ice melting FD reference and figures

## Goal and acceptance

Promote the qualified 128³ local FD trajectories to the current ellipsoid
PINO evaluation reference. Supply the original two monitoring inputs and
all 64 frozen test inputs. Keep historical run paths and the direct solver
available to reproduce archived results. Update current documentation and
the local website. Redraw the affected ranked field, ice fraction, final
contours, phase distribution and ablation figures with paired FD data.

## Outcome

Complete. The canonical ellipsoid PINO config uses the independent local
FD bank at `/root/autodl-tmp/data/icemelting3d/operator_ellipsoids_fd_test64_20261211_v1`.
It uses the current 128³ grid, float64 RK4 with nondimensional step 0.0125,
two reconstructed monitor solutions and 64 previously qualified test
trajectories. Test geometries, stored coordinates and times match the frozen
cohort exactly. The reference enters the evaluation loader. The training
loss still uses the configured nonlocal spatial rows and the run metadata
declares the chosen evaluation scheme. The old native bank remains
available to load archived configurations.

On the saved rolling 10k PINO predictions, mean phase relative L2 is
0.224393% over five times and 0.283710% at 5 s. The local FD rank 1 / 32 / 64
draws are 52 / 11 / 56. Dense PINO inference for sample 11 reproduces its
saved sampled phase within 1e-6. At 5 s, 36 FD solutions and 47 PINO fields
retain positive-phase nodes on the 128³ grid. The FD endpoint ice-volume
range is 0–0.310373% of the cube.

## Figures and checks

Updated the ranked three-dimensional evolution and XY contours, the
64-sample phase errors, the solid-volume histories and the 24 terminal
slices. Both five-case violins use the current Melting errors and retain
the other four case datasets. Five new ablation pairs show the spatial
operator and time-feature physical-time errors and pooled distributions,
and the time-derivative endpoint accuracy with the original cold wall
times. Earlier training logs stored direct-reference scalar traces. The
physical-time plots use the five measured FD frames of the final models.

The local report builds all nine pages. All 513 local links, images and
anchor targets resolved. All 22 distributed figure files match the
corresponding repository assets byte for byte, and all 11 PDFs have
embedded TrueType fonts and extractable text. The two pooled violin CSVs
match all 64 FD overview errors. Focused reference-loader and Melting
monitoring/regression tests passed. The direct numerical bank remains
a separate matched audit. No pending local work.

[Gallery data and rendering record](../../../artifacts/melting_fd_gallery.json) ·
[All ablation figures and plotting data](../../../artifacts/melting_fd_ablation_figures.json) ·
[64 reviewed phase scores](../../../artifacts/overview_phase_cohorts64.json) ·
[Reference preparation](../../../examples/icemelting3d/README.md#random-initial-ellipsoid-neural-operator-experimental).
