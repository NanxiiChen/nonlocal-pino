# Physical trajectories and mid-channel fields

Replace the late snapshots for Melting, Electropolish and Channel with
representative physical views matched to the existing checkpoints and
numerical reference data. Measure the reference cost for increasing the
channel cohort and determine which new geometries can be evaluated.
Verify exported values, site and README figure placement and reproduction.

Status: Completed. The physical galleries, full test cohorts and exported
figures are in the [gallery index](../../../assets/pino-case-coverage/README.md).
The landing README, three case READMEs, corresponding chapters, gallery
index and website builder use the verified exports.

- Melting uses all 64 pairs at five times on 128³ common nodes. Whole-volume
  mean and maximum absolute fraction differences are 0.00277 and 0.00834
  percentage points. The coarser 24³ diagnostic misses seven small residual
  ice volumes at the final time. The 61 new dense trajectories and three
  cached ones were collected in 401.49 s.
- Electropolish tracks all 64 phase-0.5 fronts at 21 times. The independent
  marching-squares and quadrature audit checked 2,688 interface profiles
  across PINO and FD101. PINO/FD median RMS roughness falls from 4.20/4.17
  to 0.99/1.02 µm. Median recession at 5 s is 7.27/7.26 µm.
- Channel time 4 minimizes mean absolute FEM centroid distance to the midpoint
  among the 13 actual frames, at 0.0329 against 0.4047 at time 3 and 0.7115
  at time 6. All 24 extra frozen model fields (draws 3–26) have been evaluated,
  with 4.09 seconds of warm CPU inference and 19.75 seconds for the full
  command. The three old geometries reproduced the original GPU predictions
  within 2.51e−6 absolute phase before the new references were computed.
- The 24 new 16-coefficient vectors pass duplicate checks against all 798
  installed rolling draws and the initial and reserved inputs. Archived
  solver timers sum to 26.05–26.27 minutes per geometry for three solves.
  With four workers the projections are about 105 minutes for 16 new cases
  and 158 minutes for 24. Model inference and postprocessing are separate.

At the initial prediction-only stage the local website build generated nine pages. All 48 case-coverage links
resolved. PNG/PDF/CSV bytes, sample counts, physical field values and plot
dimensions were checked. Modified modules compiled and `git diff --check`
passed. That earlier violin contained 259 reference-paired observations.

## Matched FEM on all 24 held-out channels

Every frozen draw (IDs 3–26) was included. All 72 mixed-FEM solves ran
from time 0 through 6. All 24 passed the original phase, velocity, pressure,
flux and wall checks on their own mapped points and on the common queries
where applicable. The maximum phase changes across all saved frames and both
query sets were 0.7400% in space and 1.3559% in time. The 16-worker FEM
run elapsed time was 57.98 minutes. Raw fields and refinement reports are in
`/root/autodl-tmp/data/channel_nsch2d/midpass24-fem-20261201`.
[Draws](../../../assets/pino-case-coverage/channel-test-extension.json) ·
[Per-draw measurements and FEM timing](../../../assets/pino-case-coverage/channel-midpass24-fem-overlay.json).

The 24-panel companion shows each existing PINO field exactly once at time 4.
Its FEM zero-phase interfaces were checked against independently reconstructed
physical edge crossings. The worst vertex discrepancy in the finished PDF was
1.02e-06 in model coordinates. The PNG was checked independently, and the PDF
field color layers match the pre-FEM gallery byte for byte. The mean snapshot
relative phase error is 2.2281%, with a range of 1.1484–3.3957%.
[PDF/PNG validation](../../../assets/pino-case-coverage/channel-midpass24-fem-overlay-validation.json).

All 312 phase frames were replayed with frozen 20k weights on CPU. Mean
full space-time error was 1.7016% and mean terminal error was 1.9795%.
The main gallery shows draw 7 (rank 1), draw 25 (rank 12) and draw 6 (rank 24).
The global violin uses 280 unique case/geometry pairs, including all 24 channels.
[Rank and per-frame measurements](../../../assets/pino-case-coverage/channel-ranked24.csv) ·
[Per-geometry distribution](../../../assets/pino-case-coverage/phase-error-violins.csv).
The example and overview READMEs, case-coverage index, website chapter and
site overview select the same data. Renderers, independent verification and
full reproduction commands are in the gallery index.

Final verification built nine HTML pages and matched all 48 case-coverage
links byte for byte to the source assets. The 24 channel values in the
combined CSV match the ranked trajectories, and the repeated time-4 CPU
predictions agree with the snapshot scores. The ranked PNG, PDF, CSV and JSON
also reproduced byte for byte from the saved arrays. All three updated PDFs
have embedded TrueType fonts. Python compilation and `git diff --check`
passed. No active task remains.
