# Ice melting PINO FD reference reassessment

## Goal and acceptance

Score the current rolling-pool 10k seed-43 checkpoint on the same 64
held-out ellipsoids and five times against the direct nonlocal and local
128³ FD field banks. Recover the published direct volume metrics, record
new paired pooled and terminal scores, and verify that all reference inputs
align. Evaluate the central slice at the same times as a front-sensitive
diagnostic.

## Status and results

Complete. The published volume predictions from the rolling-pool 10k
seed-43 checkpoint were replayed on an RTX 4090. Across all 64 cases the
maximum absolute phase difference was 1.43e-6, below the original 2e-5
replay gate. Both volume scores use those archived predictions. Both
slice scores use the same fresh GPU predictions on the central XY
plane. Reloading all arrays independently reproduced both sets of
per-case scores and the means.

| Relative phase L2 on the 64 matched cases | Direct nonlocal | FD | Change in percentage points |
| --- | ---: | ---: | ---: |
| 24³ volume, five frames | 0.09796% | 0.22439% | +0.12643 |
| 24³ volume, 5 s | 0.15881% | 0.28371% | +0.12490 |
| 128² central slice, five frames | 0.26596% | 0.55734% | +0.29138 |
| 128² central slice, 5 s | 0.47496% | 0.83839% | +0.36343 |

All 64 increase on each metric in the table. The volume pooled increase
ranges from 0.09158 (case 048) to 0.17290 (case 012) percentage points.
Substituting the saved 255³ FD solutions changed pooled PINO errors by
0.00365, 0.00212 and 0.00452 percentage points in cases 005, 008 and 012,
respectively. The primary bank uses 128³ FD and a nondimensional time
step of 0.0125.

[Per-case metrics](../../../artifacts/melting_pino_fd_evaluation.json) ·
[Reference validation](melting-fd-reference.md).

## Reproduce

```bash
source .venv/bin/activate
git show 17cfdf7831ee5064e07b32d3bb67a2adbc85f470:artifacts/overview_phase_cohorts64.json > /tmp/melting-native-overview.json
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 \
  python -m docs.tasks.melting_pino_fd_evaluation \
  --overview /tmp/melting-native-overview.json \
  --selection artifacts/melting_main_figure.json \
  --fd-dirs reports/melting-fd-reference-20261211/{base,cohort-a,cohort-b,cohort-c} \
  --fields reports/melting-pino-fd-replay \
  --output reports/melting-pino-fd-replay.json
```
