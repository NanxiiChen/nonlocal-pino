# Confined Spinodal compact graph cold-start JVP

## Goal and acceptance

Measure whether the qualified compact graph can train the original
continuous-time PINO directly from random weights and a fresh SOAP state.
Run 40000 updates under the user's 5–8 hour preference, using the existing
0.016 horizon / 0.012 Cartesian cut-cell graph and 1024 fixed training
geometries. Keep continuous-time JVP and only the nonlocal physics
residual. The independent mixed-P2 FEM is reserved for acceptance on
1025–1030 with the original common points and five times.

Choose the checkpoint by the mean of the two native development errors
at 1024 and 1031, evaluated at initialization and each 1000 steps.
Freeze the native-selected checkpoint and the 40000-step endpoint before
FEM scoring. Include the predeclared 20000-step half-budget checkpoint
to measure the time–accuracy tradeoff. Measure full wall time and GPU
active allocation. Compare per-geometry errors and time with the
archived warm-start study.

## Run and provenance

The prior warm-start study is archived at
[spinodal-spatial-only-bdf.md](spinodal-spatial-only-bdf.md).
It obtained 5.70% mean FEM error with +6k and 5.20% at its selected +15k.
This follow-up uses the same graph bank, canonical seed 42, time sampling,
16-case/16-positive-time and microbatch-four schedule, original metric and
projection. It initializes weights and optimizer together.

The independent output root is
`reports/spinodal-compact-cold-jvp-20261123/`. The cold trainer started
at 10:31 and finished at 16:47 Asia/Hong Kong on 2026-11-23. Step zero
wrote the seed-42 model and new SOAP state with hashes and had a native
development mean of 96.2464%. After training completed, the separate FEM
owner locked and scored all three prescribed checkpoints. The full process
took 22535.73 s on the RTX 5090 D with a fresh compilation cache.
Active GPU memory peaked at 4.91 GiB and the median warm update took
0.53984 s. FEM scoring is timed separately.

An independent CPU reconstruction from seed 42 matched all 119 model
and 414 optimizer leaves bit-for-bit. The record is
`initialization-independent-check.json`. The actual draw tape contains
40000 × 16 geometry slots, all in 0–1023, and 40000 × 17 physical time
values with a leading zero and 16 positive times. The native-development
score monitors 1024 and 1031 outside the update. The six FEM cases are
used only by the frozen-model audit.

At step 10000, cold training took 6037.44 s and the native development
mean was 10.2211%, with 5.7296% on 1024 and 14.7125% on 1031.
The step-20000 checkpoint and optimizer were saved after 11539.52 s.
Their native development mean is 7.3885%, with 4.3803% on 1024 and
10.3966% on 1031. The historical production training generated rolling
geometries. This trial draws each update from the fixed pool established
in the earlier warm controls. Both development geometries and the six
FEM acceptance geometries are disjoint from that pool.

## FEM acceptance and elapsed time

| Geometry | Direct nonlocal | Cold +20k | Cold +35k, native-selected | Cold +40k | Warm +6k | Warm +15k |
|---|---:|---:|---:|---:|---:|---:|
| 1025 | 2.20% | 13.22% | 9.10% | 8.17% | 5.61% | 4.76% |
| 1026 | 2.79% | 11.97% | 11.92% | 11.98% | 9.37% | 8.76% |
| 1027 | 1.82% | 5.10% | 3.29% | 3.08% | 3.25% | 2.81% |
| 1028 | 1.85% | 6.43% | 6.30% | 6.06% | 5.45% | 5.44% |
| 1029 | 2.16% | 17.32% | 13.22% | 12.35% | 7.66% | 6.62% |
| 1030 | 1.60% | 4.37% | 4.01% | 3.73% | 2.86% | 2.80% |
| Mean | 2.07% | 9.74% | 7.98% | 7.56% | 5.70% | 5.20% |
| Below 5% | 6/6 | 1/6 | 2/6 | 2/6 | 2/6 | 3/6 |

The same previously used six-case benchmark and five physical snapshots
provide this equal-query, pooled phase relative L2 comparison. It measures
one seed with a fixed training library. The native-only selector chose
35000 at 5.5194% mean on the two development graphs. The fixed 40000
endpoint had 5.7103% native mean and lower FEM benchmark error. The
half-budget and native-selected checkpoints were reached after 3 h 12 min
and 5 h 30 min, respectively. The full cold run took 6 h 16 min. The second
half reduced the benchmark mean by 2.17 percentage points. The 1026 and 1029
PINO-to-native differences at 40000 were 12.49% and 13.21% on the common
queries, while the direct compact graph differed from FEM by 2.79% and 2.16%.
All three learned checkpoints preserved weighted mass to 7.80e-9 and
their graph free energy decreased at the five saved times.

The best measured cold FEM mean of 7.56% remains above the preferred 5%
and the existing warm result of 5.20%. The warm +6k and +15k
checkpoints took 66 minutes and 2 h 31 min after the existing checkpoint.
The old-graph pretraining took a separate 2 h 15 min on the RTX PRO 6000.
The summed checkpoint times of about 3 h 21 min and 4 h 46 min are
descriptive because the devices and geometry refresh policies differed.
This trial recommends reusing the earlier checkpoint when available
for this fixed-bank target. A rolling training pool is compatible with JVP
and requires generating each new compact graph and its loss metric.

## Verified outputs and changed files

The [machine-readable results](../../../artifacts/spinodal_compact_cold_jvp_results.json)
contain the frozen receipts, per-case phase norms, regional scores, and
time and memory measurements. The raw root contains all checkpoint files,
the complete training draw tape, phase prediction arrays, and the observed
development curve under `figures/`. Its PDF passed embedded Helvetica,
editable vector, and 6–7 pt size checks. The preview was inspected.

Task changes add an explicit fresh-start mode to the research JVP trainer,
freeze and verify the FEM benchmark, and plot the measured training curve.
The example README links this report. Project memory was finalized in
`docs/PROGRESS.md`, `docs/DECISIONS.md`, and this archived task.

## Exact reproduction

The prior archived study prepares the read-only compact graph and native
development trajectories. From the repository root, choose a fresh output
directory and run the retained launchers in the JAX environment.

```bash
cd /root/nonlocal-pinn
source_study=reports/spinodal-compact-cold-jvp-20261123
study=reports/spinodal-compact-cold-jvp-reproduction
mkdir "$study"
bash "$source_study/launch.sh" "$study"
bash "$source_study/finalize.sh" "$study" "$study/results.json"
PYTHONPATH="/tmp/pino-pdf-audit:$PWD/scripts" .venv/bin/python -m docs.tasks.spinodal_compact_cold_jvp_plot \
  --history "$study/cold-cartesian/history.jsonl" --output "$study/figures" \
  --font /root/.local/share/fonts/pino/Helvetica.ttf --pdffonts /tmp/pino-poppler-audit/usr/bin/pdffonts
```

The launcher uses an empty persistent JAX compilation cache at its new
output path, records process launch-through-exit wall time, and retains
both initialization and finished model and optimizer states. The bank,
FEM refs, and checkpoints from the earlier study stay read-only.
The convergence figure uses only actual development evaluations and their
recorded in-process wall time. Axis values are phase-error ratios.
