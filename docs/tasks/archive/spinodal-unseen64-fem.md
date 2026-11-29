# Spinodal unseen64 FEM generalization acceptance

## Goal and acceptance

The user requests substantially more independent FEM evaluation geometries
that have entered neither training nor parameter/checkpoint selection.
Freeze the online cold step34000 model and evaluate64 new geometries from
the unchanged prior. Report equal-query pooled phase relative L2 at the
five original physical times, distribution statistics, fraction below5%,
regional diagnostics and reference accuracy. Keep the old six-case result
separate. No retraining or selection using the new FEM cohort is allowed.

## Final outcome

Completed on 2026-11-29 Asia/Hong Kong. All 64 fresh geometries remain in
the cohort and have independently qualified FEM references. Both frozen
models, raw-field metric recomputation and all three PDF/PNG figure pairs
passed verification. No training or model selection used these cases.
No blocker or queued work remains.

| Model on the same new 64 cases | Mean | Median | P90 | P95 | Worst | Below 5% |
|---|---:|---:|---:|---:|---:|---:|
| Historical width 256, fixed pool, fine-only cold 40k | 5.0250% | 4.3430% | 9.3766% | 10.2770% | 11.6107% | 43/64 (67.19%) |
| Current width 384, rolling coarse/fine cold 20k+14k | **4.6871%** | **4.1328%** | **7.3494%** | **9.0438%** | 11.9636% | 44/64 (68.75%) |

The current model's sample mean is below 5%, but 20 of 64 cases exceed
5% and the worst exceeds the old six-case worst. Its geometry-bootstrap
95% mean interval is **4.1927–5.2217%**, so this finite sample does not
establish a population mean below 5%. This interval is conditional on this
one frozen model and the unchanged geometry prior; it does not include
training-seed or reference discretization uncertainty.

The paired mean improvement is **0.3379 percentage points**, or 6.72%
relative to the historical model's mean. Of 64 geometries, 34 improve and
30 worsen. The paired geometry-bootstrap 95% interval is
**−0.0393 to +0.7257 percentage points**, including zero. The independent
cohort therefore provides insufficient evidence for a stable advantage
of this combined width/sampling/schedule change. It is not a pure
online-sampling ablation. Keep the current online model as the measured
candidate without promoting it as universally superior or all-case <5%.

The old six-case means (7.5629% fixed versus 5.4429% current) remain a
separate known benchmark. Their larger apparent 28.03% relative improvement
does not reproduce at that magnitude on the new cohort. Combining the
six reused cases with the new 64 would obscure this distinction.

### Independence and fixed metric

The primary checkpoint was fixed before drawing/solving the new cohort:
`8828f8ccf66d56c5351525533a0bf0507ee27ffbdefbfd4497c7c8e3bfa498ee`.
The historical endpoint control was also fixed before any new model score:
`c1973d82bc83d6e1dd74345e669089c27d87d806fb27f2b170b004384fc671a9`.
Actual new hole tuples, including hole-permutation identity, are disjoint
from 11945 original input/rolling/selection/benchmark identities. The
32 native validation draws that selected the primary model are excluded.

All 64 draws 2000000–2000063 use the unchanged two-hole geometry prior,
fixed ambient initial texture, beta 1, mobility 0.02, epsilon 0.06 and
physical times 0, 0.75, 1.5, 2.25, 3. The main metric is each geometry's
equal-query phase-only pooled space-time relative L2, followed by
across-geometry statistics. It is not the mean of per-time errors.
Inference uses original Gmsh h=0.035 triangle-centroid physical queries;
the PINO inputs use the same calibrated 0.016/0.012 graph as training.
This measures geometry generalization under the same initial condition
and physical parameters, not out-of-prior or new-parameter generalization.

### FEM precision and physical checks

FEniCS uses the unchanged independent mixed-P2, BE-started BDF2 solver.
There were **204 completed integrations**: three per geometry plus two
more for each of six spatially refined cases. All temporal checks use
0.0025 versus 0.00125 at the actual accepted fine mesh. No geometry was
discarded. The accepted space pair is 0.035/0.025 for 58 cases and
0.025/0.018 for six cases; no case required the final 0.013 level.

| Maximum reference sensitivity/check | Measured | Gate |
|---|---:|---:|
| Phase space difference, maximum saved time | 0.9369% | <1% |
| Phase time difference, maximum saved time | 0.0010801% | <1% |
| Positive-time chemical space difference | 1.3730% | <5% |
| Positive-time chemical time difference | 0.0009132% | <5% |
| Absolute FEM mass drift | 4.61e-16 | <1e-8 |
| Maximum saved FEM energy increase | 0 | <1e-8 |

These were independently recomputed from all retained accepted coarse,
time-coarse and fine trajectories using the legacy norm, including raw
target identity/hash checks. See `reference-raw-audit.json`.
The maximum equal-query pooled phase refinement difference is 0.8810%.

Re-scoring identical model predictions against the retained spatially
coarser FEM references changes mean errors from 4.6871/5.0250% to
4.7471/5.0672% (current/historical). The paired gain changes from
0.3379 to 0.3201 percentage points, a sensitivity of 0.0178 points.
Time refinement changes the paired gain by only 0.0000355 points.
The below-five counts stay 44/43 for either space/time choice. Reference
resolution therefore has much less effect on this paired mean gap than
the observed geometry-sampling uncertainty. Primary scores always use
the predeclared accepted fine FEM fields, not the most favorable level.

The current PINO's maximum weighted mass drift is 2.39e-8; saved graph
energy decreases in all 64 cases. These are five-snapshot checks.
Its secondary volume-weighted regional means are 4.6653% whole volume,
4.7027% interior, 4.6143% fixed 0.06 wall band, 3.9151% outer-wall part
and 6.1723% hole-wall part. Errors remain both inside and near holes;
this acceptance does not isolate a new boundary-closure mechanism.

### Cost and retained evidence

All FEM references took **2 h 7 min 30 s**, from 19:57:42 to 22:05:12
Asia/Hong Kong, with eight CPU processes. JAX GPU inference began only
after that FEniCS pool exited. The current 64-case prediction/diagnostic
evaluation stopwatch records 11.89 s, excluding initial import/model-load
setup. Both models, verification and initial figures finished by 22:06:13.
No training was repeated. Runtime package versions are retained separately.

- [Primary verified numerical result](../../../artifacts/spinodal_unseen64_fem_results.json).
- [Paired model comparison](../../../artifacts/spinodal_unseen64_fem_comparison.json).
- Raw root: `reports/spinodal-unseen64-fem-20261129/`.
- `cohort-freeze.json`, `inputs-manifest.json`, frozen `model.eqx` and
  `physics-config.json`: primary model, geometry identities and prescribed inputs.
- `baseline-fixed40k/freeze.json`, model and config: independently frozen control.
- `fem-manifest.json`, `fem/<draw>/`: all 204 raw solves, mesh attempts,
  accepted references, query meshes and physical diagnostics.
- `reference-raw-audit.json`, `independent-audit.json`:
  independent reference and 64-case prediction metric recomputation.
- `results.json`, `comparison.json`, `reference-error-sensitivity.json`,
  `per-geometry-errors.csv`: all scores and precision sensitivities.
- `predictions/` and `baseline-fixed40k/predictions/`: raw common-point fields.
- `figures/unseen64-errors.pdf/png`: empirical CDF and every actual saved-time
  error; shaded SD is across geometries, not a confidence band.
- `figures/unseen64-fixed-versus-rolling.pdf/png`: paired empirical CDF/scatter
  on all 64 cases; no smooth density or new selection.
- `figures/unseen64-ranked-fields.pdf/png`: original triangle-cell values at
  time 3, predeclared ranks 0/31/63 (draws 2000060/2000031/2000055), common
  phase limits ±0.9 and error limits ±0.2, no display interpolation.
- `figures/figures.json`, `comparison-figures.json`: numerical sources,
  actual font path, rank rules and PDF checks. All three pairs passed
  embedded Helvetica, editable vector text at 6–7 pt, 170 mm width and
  actual visual inspection. The earlier tick-spacing version is retained.

The primary test cohort stays untouched by model updates in this study.
If future tuning uses these outcomes, it becomes a known benchmark for
that later work rather than a new blind test.

## Execution history (completed)

Active on2026-11-29 Asia/Hong Kong. The prior run is complete; checkpoint
`reports/spinodal-online-cold-jvp-20261129/fine/model-34000.eqx` has SHA256
`8828f8ccf66d56c5351525533a0bf0507ee27ffbdefbfd4497c7c8e3bfa498ee`.
Use a separate output root `reports/spinodal-unseen64-fem-20261129/`.
Freeze geometry draws2000000–2000063 before any predictions or FEM results.
Audit actual holes against the original bank, all online generation receipts
and native validation draws1000000–1000031, including swapped-hole identity.
Use the original sampler, seed42 and continuous prior without rejection on
model errors. No external blocker is known.

Frozen inputs and model are prepared. The 64 geometries are disjoint from
11945 recorded training/validation/benchmark identities, including swapped
hole identities. The eight-process FEM stage started at19:57:42 Asia/Hong Kong.
`owner.pid`, `owner.log`, `fem.log` and per-case `attempts.json`/`report.json`
are the exact resume points. `run.sh` executes model inference only after
the whole FEniCS pool exits, then recomputes all64 raw prediction errors.
The separate `plot-final.sh` waits for this verified acceptance marker.
Four focused identity/norm/positive-time-chemical/statistics regressions pass.

Existing reference
convention: mesh0.035/0.025, dt0.0025/0.00125, maximum-time phase sensitivity
<1%, positive-time chemical sensitivity<5%, mass and saved energy gates1e-8.
Retain a bounded explicit finer-mesh ladder for numerical qualification only;
never replace a difficult geometry. Every current GPU process has exited.
Run FEniCS and JAX GPU evaluation sequentially in their separate environments.

## Context

The known six-case benchmark gives mean5.4429%, worst7.2039%,2/6below5%.
The34-case native validation mean is3.8646%, but those cases selected the
checkpoint and are excluded here. This new64-case cohort is acceptance-only.
Initial texture and physical parameters remain fixed; generalization scope
is hole centers/radii under the same prior, not unseen initial conditions
or material parameters. The sampling uses fixed draw IDs before outcomes.

## Verification record

Completed. All original data, weights and configuration defaults are preserved.
No Git history operation is authorized.

All helpers are in `docs/tasks/spinodal_unseen64_fem.py` and
`spinodal_unseen64_plot.py`. Original solver sources are copied and hashed
under the independent output root. No training code or loss changed.
Per-case reference checks retain maximum-time volume-weighted phase and
positive-time chemical differences, plus pooled volume/equal-query phase
differences. Accepted space meshes may refine through0.035/0.025/0.018/0.013.
Temporal refinement is checked again at every new fine mesh, with0.0025/0.00125.
Failures stay in place rather than being replaced with easier geometries.

Before any new PINO prediction, `figure-plan.json` fixes empirical CDF and
common-time errors on all64 plus best/lower-middle/worst field ranks0/31/63.
Statistics use linear empirical quantiles and a20000-resample geometry
bootstrap seed20261129 for the mean's approximate95%interval. It describes
geometry-sampling uncertainty for this fixed model, not across-seed uncertainty.

At20:12 the first seven references passed; draw2000006 needed the declared
next spatial level because its0.035/0.025 maximum-time phase difference
was1.0500%. Keep it in the cohort and continue0.025/0.018 with a new
time check at0.018. No current-model error on this cohort has been viewed.
Runtime/package versions are recorded in `environment-fem.json` and
`environment-jax.json`; no numerical source has changed after freezing.

At20:20, before any new64model prediction, freeze the prior width256
fixed-pool cold40k endpoint as a separate historical control. Its model hash
is `c1973d82bc83d6e1dd74345e669089c27d87d806fb27f2b170b004384fc671a9`.
`baseline-fixed40k/freeze.json` retains the exact choice and identical physical
and fine-graph setup. `baseline-final.sh` waits for primary acceptance,
then runs only this second fixed model on the same references. It writes
`comparison.json` and `comparison-complete`; no extra FEM is involved.
The new helper is `docs/tasks/spinodal_unseen64_baseline.py`. Primary output
and cohort remain unchanged. Paired geometry bootstrap gain is predeclared;
the combination of width, sampling and graph schedule remains confounded.

At20:34,15/64references passed and17initial fine solves had finished.
Draws2000013/2000016 need the next spatial pair, while2000006 already
passed its extra refinement. Initial-stage median times are160.9/203.0/361.7s
for space/time/fine; next-level medians observed so far are429.6/756.5s.
With eight workers, estimated full reference completion is around22:00,
conservatively22:30 Asia/Hong Kong. This was reported in response to the
user's timing question; continue the active evaluation without retraining.
`comparison-plot-final.sh` waits for both the paired comparison and primary
figures; final completion also requires `comparison-figure-complete`.

At21:28,48/64references passed, five after extra mesh refinement; maximum
accepted phase space sensitivity so far is0.9369%. An additional CPU-only
raw audit is prearmed: `reference-audit-final.sh` waits for the FEniCS pool
to exit, then `spinodal_unseen64_reference_audit.py` independently recomputes
all accepted coarse/fine space/time differences using the legacy norm,
matches reference arrays to the actual final solver trajectories and
rechecks identities, hashes, mass and energy. Require
`reference-raw-audit.json` and `reference-audit-complete` before completion.

## Exact reproduction

Run from the repository root. These commands reproduce the same64draws,
not another fresh test cohort. Use a new output directory; the source model
and all existing references remain read-only. `verify` writes the complete
raw-field audit in that output and synchronizes the repository's current
summary `artifacts/spinodal_unseen64_fem_results.json`; every historical
raw result remains in its original report directory.

```bash
cd /root/nonlocal-pinn
study=reports/spinodal-unseen64-fem-reproduction
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
JAX_PLATFORMS=cpu .venv/bin/python -m docs.tasks.spinodal_unseen64_fem freeze --output "$study"
.venv/bin/python -m docs.tasks.spinodal_unseen64_baseline freeze --study "$study"
/root/miniconda3/envs/fenicsenv/bin/python -u -m docs.tasks.spinodal_unseen64_fem fem --output "$study"
.venv/bin/python -m docs.tasks.spinodal_unseen64_reference_audit --study "$study"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false'
export JAX_COMPILATION_CACHE_DIR="$PWD/$study/jax-cache"
.venv/bin/python -u -m docs.tasks.spinodal_unseen64_fem evaluate --output "$study"
.venv/bin/python -m docs.tasks.spinodal_unseen64_fem verify --output "$study"
date -Is > "$study/acceptance-complete"
.venv/bin/python -m docs.tasks.spinodal_unseen64_baseline evaluate --study "$study"
.venv/bin/python -m docs.tasks.spinodal_unseen64_sensitivity --study "$study"
PYTHONPATH="/tmp/pino-pdf-audit:$PWD/scripts" .venv/bin/python -m docs.tasks.spinodal_unseen64_plot \
 --study "$study" --output "$study/figures" \
 --font /root/.local/share/fonts/pino/Helvetica.ttf --pdffonts /tmp/pino-poppler-audit/usr/bin/pdffonts
PYTHONPATH="/tmp/pino-pdf-audit:$PWD/scripts" .venv/bin/python -m docs.tasks.spinodal_unseen64_comparison_plot \
 --study "$study" --output "$study/figures" \
 --font /root/.local/share/fonts/pino/Helvetica.ttf --pdffonts /tmp/pino-poppler-audit/usr/bin/pdffonts
```

Tests already passed:
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest tests.test_spinodal_unseen64_fem -v`.
All new helper modules passed focused compilation; `git diff --check` passed.
Numerical completion, final raw-field recomputation and actual figure review
all passed. Unchanged tests were not repeated after the full numerical run.

## All64 per-geometry errors

Positive gain means lower current-model error. Percentages use the primary accepted fine FEM reference.

| Draw | Fixed40k | Rolling34k | Gain (percentage points) | Accepted fine FEM h |
|---|---:|---:|---:|---:|
| 2000000 | 3.0626% | 3.8577% | -0.7952 | 0.025 |
| 2000001 | 7.2395% | 3.9620% | +3.2775 | 0.025 |
| 2000002 | 4.6165% | 4.7835% | -0.1670 | 0.025 |
| 2000003 | 4.8335% | 7.1671% | -2.3336 | 0.025 |
| 2000004 | 4.3823% | 6.0411% | -1.6587 | 0.025 |
| 2000005 | 7.1164% | 5.6665% | +1.4499 | 0.025 |
| 2000006 | 6.9673% | 4.3734% | +2.5938 | 0.018 |
| 2000007 | 3.4127% | 2.2756% | +1.1371 | 0.025 |
| 2000008 | 3.0042% | 3.5980% | -0.5938 | 0.025 |
| 2000009 | 4.3787% | 3.1997% | +1.1790 | 0.025 |
| 2000010 | 5.4250% | 5.9062% | -0.4811 | 0.025 |
| 2000011 | 5.7102% | 3.9346% | +1.7756 | 0.025 |
| 2000012 | 4.9027% | 3.9293% | +0.9734 | 0.025 |
| 2000013 | 10.2550% | 8.2928% | +1.9622 | 0.018 |
| 2000014 | 8.7955% | 5.8808% | +2.9147 | 0.025 |
| 2000015 | 2.9974% | 4.8474% | -1.8501 | 0.025 |
| 2000016 | 4.4034% | 5.5958% | -1.1924 | 0.018 |
| 2000017 | 10.2809% | 8.5566% | +1.7243 | 0.018 |
| 2000018 | 4.1191% | 5.3190% | -1.1999 | 0.025 |
| 2000019 | 5.3326% | 2.1377% | +3.1949 | 0.025 |
| 2000020 | 2.7637% | 2.8671% | -0.1034 | 0.025 |
| 2000021 | 4.1841% | 4.5209% | -0.3368 | 0.025 |
| 2000022 | 4.3091% | 4.4886% | -0.1795 | 0.025 |
| 2000023 | 3.2622% | 4.2540% | -0.9918 | 0.025 |
| 2000024 | 2.5987% | 3.6376% | -1.0389 | 0.025 |
| 2000025 | 5.7647% | 5.3043% | +0.4604 | 0.025 |
| 2000026 | 10.5429% | 5.8584% | +4.6845 | 0.018 |
| 2000027 | 2.2808% | 3.2842% | -1.0034 | 0.025 |
| 2000028 | 8.0895% | 11.4408% | -3.3513 | 0.025 |
| 2000029 | 4.7928% | 4.2518% | +0.5410 | 0.025 |
| 2000030 | 2.8059% | 3.1590% | -0.3530 | 0.025 |
| 2000031 | 4.1457% | 4.0138% | +0.1318 | 0.025 |
| 2000032 | 3.7079% | 3.2723% | +0.4356 | 0.025 |
| 2000033 | 3.1257% | 3.4066% | -0.2809 | 0.025 |
| 2000034 | 5.7610% | 4.7609% | +1.0002 | 0.025 |
| 2000035 | 3.1519% | 2.1014% | +1.0505 | 0.025 |
| 2000036 | 4.5407% | 3.5335% | +1.0071 | 0.025 |
| 2000037 | 8.1126% | 9.1297% | -1.0171 | 0.025 |
| 2000038 | 6.7099% | 5.3264% | +1.3835 | 0.025 |
| 2000039 | 5.9041% | 4.2724% | +1.6317 | 0.025 |
| 2000040 | 11.6107% | 7.2498% | +4.3609 | 0.025 |
| 2000041 | 4.1047% | 3.6355% | +0.4692 | 0.025 |
| 2000042 | 3.8323% | 3.0975% | +0.7348 | 0.025 |
| 2000043 | 9.6257% | 9.8627% | -0.2371 | 0.025 |
| 2000044 | 2.5567% | 2.7698% | -0.2132 | 0.025 |
| 2000045 | 2.5952% | 3.4388% | -0.8436 | 0.025 |
| 2000046 | 3.4307% | 4.4838% | -1.0532 | 0.025 |
| 2000047 | 3.9427% | 5.6081% | -1.6654 | 0.025 |
| 2000048 | 6.1121% | 3.9020% | +2.2100 | 0.025 |
| 2000049 | 3.7002% | 2.5731% | +1.1271 | 0.025 |
| 2000050 | 4.9297% | 4.8485% | +0.0812 | 0.025 |
| 2000051 | 3.4888% | 2.2060% | +1.2828 | 0.025 |
| 2000052 | 2.7039% | 2.3613% | +0.3426 | 0.025 |
| 2000053 | 4.2399% | 3.4349% | +0.8050 | 0.025 |
| 2000054 | 3.8703% | 5.1515% | -1.2813 | 0.025 |
| 2000055 | 10.3905% | 11.9636% | -1.5730 | 0.025 |
| 2000056 | 4.0060% | 3.6407% | +0.3653 | 0.025 |
| 2000057 | 4.4113% | 3.4883% | +0.9230 | 0.025 |
| 2000058 | 4.3769% | 3.5672% | +0.8097 | 0.025 |
| 2000059 | 10.1546% | 7.3921% | +2.7625 | 0.018 |
| 2000060 | 1.6504% | 1.9932% | -0.3428 | 0.025 |
| 2000061 | 2.9353% | 3.6584% | -0.7231 | 0.025 |
| 2000062 | 2.5468% | 2.9894% | -0.4426 | 0.025 |
| 2000063 | 2.5957% | 4.4483% | -1.8526 | 0.025 |

## /task-end

Completed: independent64-cohort identity audit and checkpoint freezing,204
FEM integrations and individual space/time/physical gates, independent raw
reference recheck,64-case current-model scoring and raw metric reloading,
the predeclared historical endpoint control, paired bootstrap statistics,
reference-resolution sensitivity, full CSV and three verified PDF/PNG pairs.
No blocker, retraining, checkpoint reselection or queued work remains.

Diff-level work: six opt-in research helpers for frozen preparation, local
reference solving, independent raw audits, two-model inference/comparison,
precision sensitivity and plots; four focused regressions; primary and
paired artifact summaries; stable README/development guidance. Production
training APIs/defaults and historical weights/reference fields are unchanged.

Four focused tests passed; the new norm agrees with all six known benchmark
metrics to1e-12. All64 raw FEM and model metrics, case/point/time identities
and hashes were checked. Final source/checkpoint/artifact/CSV/document checks
and `git diff --check` passed. All five owners exited and the GPU is idle.
Memory files: `docs/PROGRESS.md`, `docs/DECISIONS.md`, and this task archive.
