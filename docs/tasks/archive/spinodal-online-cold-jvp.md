# Spinodal online-geometry cold JVP

## Goal and acceptance

Train the compact visible quadratic graph PINO with online rolling geometry,
random network initialization, fresh SOAP state and continuous-time JAX JVP.
The user explicitly requires cold start and permits increased model size and
training duration. FEM remains acceptance-only. Freeze native-selected and
fixed-final checkpoints before evaluating the known six FEM geometries.

The graph is horizon 0.016 and cut-cell spacing 0.012 with section order 32.
The user permits a coarser first stage followed by the fine graph, both
with rolling geometry. The candidate coarse stage uses horizon 0.032 and
spacing 0.024. Its full-graph BDF errors are 2.3488% and 5.7562% on the
two development geometries. Graph switching regenerates the active
draw IDs at the new quadrature and restores the same model and optimizer.
Use the original continuous geometry prior. Reuse the existing deterministic
rolling controller with 1024 slots, 32 replacements every 100 updates, bounded
prefetch and an input-only compact graph builder. Replacing a slot must also
invalidate its cached sparse residual metric. Keep development 1024/1031
and acceptance 1025–1030 disjoint from all generated geometries.

## Final outcome

Completed on 2026-11-29. The cold rolling run and every native/FEM audit
passed; the all-six-below-five-percent accuracy target was **not met**.
The selected model is the fixed global-step-34000 endpoint. Both checkpoint
files have SHA-256
`8828f8ccf66d56c5351525533a0bf0507ee27ffbdefbfd4497c7c8e3bfa498ee`.
No further training remains queued. The user stop policy cancelled the
otherwise eligible 10000-step continuation before FEM scoring.

| Setting | Steps | Training time | Six-case FEM mean | Worst | Below 5% |
|---|---:|---:|---:|---:|---:|
| Historical fixed-pool cold, width 256, fine graph | 40000 | 6 h 16 min, RTX 5090 D | 7.5629% | 12.3528% | 2/6 |
| Current rolling coarse, width 384 | 20000 | 1 h 59 min 31 s | 9.5108% | 13.9135% | 1/6 |
| Current rolling coarse then fine, width 384 | 20000 + 14000 | 5 h 58 min 26 s | **5.4429%** | **7.2039%** | **2/6** |
| Historical warm fine continuation, width 256 | old 50k + 15k selected | +2 h 31 min after prior training, different devices | 5.1992% | 8.7580% | 3/6 |
| Fine graph direct integration, without a trained network | — | Earlier reference study | 2.0678% | 2.7858% | 6/6 |

The new mean is 28.03% lower than the earlier fixed-pool cold endpoint,
and the worst error is 41.68% lower. Four cases improve and two worsen;
the number below five percent is unchanged. Different devices, model width,
sampling and schedule prevent attributing these changes to graph staging
alone or claiming a hardware-normalized speedup. No matched width-384
rolling fine-only cold arm was run.

| Geometry | Fixed cold 40k | Historical warm | Rolling coarse 20k | Rolling coarse + fine 34k | Fine direct |
|---|---:|---:|---:|---:|---:|
| 1025 | 8.1705% | 4.7603% | 13.9135% | 6.4966% | 2.2004% |
| 1026 | 11.9811% | 8.7580% | 11.0160% | 7.2039% | 2.7858% |
| 1027 | 3.0842% | 2.8080% | 5.8644% | 3.2094% | 1.8153% |
| 1028 | 6.0556% | 5.4450% | 8.1745% | 6.9328% | 1.8492% |
| 1029 | 12.3528% | 6.6246% | 13.8014% | 5.4293% | 2.1576% |
| 1030 | 3.7334% | 2.7993% | 4.2947% | 3.3854% | 1.5983% |

The 34-case native validation mean decreases across the saved fine
checkpoints from 6.3722% at the graph switch to 3.8646% at step 34000.
Its worst case is 9.8906%. The final two-monitor mean is 4.6815%.
The last 2000 updates still reduce the broader validation mean from
4.2408% to 3.8646%; this finite-budget stopping point is not evidence of
full optimization convergence or zero future payoff.

Training uses only prescribed inputs and nonlocal PDE residuals with time
JVP. The 1024-slot pool replaces 32 geometries every 100 updates and
actually samples 11856 distinct geometry identities across both stages.
The two fixed progress monitors and 32 new validation geometries never
enter gradient batches. The six FEM cases only enter the frozen acceptance
audit. They remain the known benchmark reused in earlier studies, not a
fresh blind sample of the complete geometry prior.

### Recommended bounded recipe and remaining gap

Retain this as the verified cold **online** candidate: width 384, seed 42,
fresh SOAP, batch 16, 16 positive times and microbatch 8; 20000 updates at
\(\delta=0.032,h=0.024\), followed by 14000 at
\(\delta=0.016,h=0.012\). Both stages use visible quadratic cut-cell
quadrature of order 32 and the previously qualified scalar lattice-moment
calibration. Model, optimizer, physical parameters and active geometries
are retained at the graph switch. This is an empirically useful calibrated
sparse spatial graph; the earlier fixed-horizon refinement limitations
remain documented in the spatial-study archive. Production defaults and
all historical checkpoints remain unchanged.

The current RTX 3090 reports 48 GiB. Peak active allocation is 6.44 GiB
coarse and 17.66 GiB fine; fine allocator reservation reaches about 34 GiB.
Median warm updates are 0.3139 and 0.9396 seconds. Whole-process training
time includes setup, compilation, rolling preparation waits, native
monitoring and saves. Reference preparation, resource probes and final
acceptance/figures are separate. A 96 GiB GPU was not needed for this run.

Across installed online inputs, coarse graphs have 1043–1153 nodes and
maximum row degrees 6–8, while fine graphs have 3961–4441 nodes and
maximum row degrees 6–7. Padding remains explicit at 1536/4608 nodes and
16 neighbors. Maximum constant-mode defect is 2.11e-11, weighted exchange
asymmetry 4.44e-16, and weighted conservation defect 2.12e-15. All 1024
active geometries and their analytic areas match across the graph switch.

The fine graph's direct FEM discrepancy is about 2.07%, while the trained
network's same-query native-fit mean is about 5.34%. These are separately
measured norms, not additive error components. This points to substantial
remaining representation/optimization error. Regionally the volume-weighted
FEM errors are:

| Region | Coarse endpoint | Selected fine endpoint |
|---|---:|---:|
| Whole physical volume | 9.3435% | 5.3675% |
| Interior | 9.5017% | 5.4057% |
| Fixed 0.06 wall band | 9.1478% | 5.2780% |
| Outer-wall part | 7.3522% | 4.3720% |
| Hole-wall part | 13.2895% | 7.4502% |

Both interior and wall regions improve. Hole walls remain harder, but the
remaining error is not confined to them. This run does not isolate a new
boundary-closure mechanism. The selected model's maximum weighted mass
drift is 2.26e-8 and all six saved graph-energy histories decrease; this
checks the five saved times, not every continuous-time query.

### Evidence

- [Verified per-case results](../../../artifacts/spinodal_online_cold_multilevel_results.json).
- Raw root: `reports/spinodal-online-cold-jvp-20261129/`.
- Frozen identities, graph transfer and checkpoint hashes: `fem-freeze.json`.
- Fixed broader selection: `native-validation/request.json`, `manifest.json`
  and `native-validation-checkpoints.json`.
- FEM arrays/reports: `native-selected/`, `final-endpoint/`, `coarse-as-trained/`.
- `figures/rolling-native-convergence.pdf` and `.png`: raw native monitor
  errors against each stage's actual measured time; no smoothing or CI.
- `figures/native-validation-selection.pdf` and `.png`: all eight saved
  checkpoints on the fixed 34-case native cohort.
- `figures/fem-heldout-time.pdf` and `.png`: six FEM phase-error curves at
  common physical times. Native-selected and final are identical and share
  one curve.
- `figures/fem-regional-differences.pdf` and `.png`: original FEM-cell
  centroid signed differences at time 3 for predeclared 1026/1028, fixed
  inner/wall masks and shared color limits ±0.3; no display interpolation.
- `figures/figures.json`: actual font path, raw sources, dimensions and PDF
  checks. All four pairs passed embedded Helvetica, editable text, vector
  content, 6–7 pt and visual inspection. Figures are 170 mm or 85 mm wide.
- Spatial/time sensitivity and direct-graph comparisons remain in
  [the previous spatial study](spinodal-spatial-only-bdf.md); this run
  changes the training workflow, not the qualified fine direct reference.

## Run history (completed)

At 18:23 Asia/Hong Kong the user authorized accepting a bounded experiment
when gains flatten. Finish the existing fine stage at global update 34000
and cancel the optional extension. The updated `qualify-budget.py` requires
`stop-after-base.json` and records how many extra updates the superseded
rule would have allowed. The original rule is retained as
`qualify-budget.before-user-stop.py`. This change precedes all new-model
FEM scoring. The fine stage, 34-case native selection and six-case FEM
audit subsequently completed. No blocker or queued follow-up remains.

The fixed-pool 40k cold result is 7.56% mean FEM error and the previous
warm continuation reached 5.20%. The available GPU now reports RTX 3090,
48 GiB. Compare resource probes for width 256 and 384 before fixing the
formal budget. The output root is
`reports/spinodal-online-cold-jvp-20261129/`.

The formal cold run started on 2026-11-29 at 13:43 Asia/Hong Kong. Width
384 uses 20000 coarse steps followed by 14000 fine steps, batch 16 with
microbatch 8, and the same 100-step/32-case rolling refresh in both stages.
The budget estimates 9.84 hours on this GPU. `training-owner.log`,
`coarse.log`, `fine.log` and the stage history files are the resume
points. A prearmed finalizer checks draw receipts and the graph transition,
locks native-selected and fixed-final fine checkpoints, then scores FEM.
No external blocker is known.

At fine step 23000 the two-monitor mean was 7.5232%, following 7.0629%
at the graph switch. Before viewing any new-model FEM result, fix 32 more
native validation geometries at stateless draws 1000000–1000031 and use
all 34 cases to select among the saved fine checkpoints. Their reference
generation completed successfully. These draws lie outside the complete
planned training prefix and stay outside the training payload. Checkpoint
selection now uses this broader mean. The two original cases remain the
training progress monitors. The six-case FEM cohort remains acceptance-only.
Score the fixed coarse endpoint separately after all checkpoints are frozen.

The existing five rolling/restart tests and three compact input and metric
replacement tests passed. The extra 512 geometry screen found 1043–1149
coarse nodes and 3963–4427 fine nodes, each at degree at most 7. Explicit
capacities are 1536/4608 nodes and 16 neighbors. The first Ampere Triton
compilation was stopped before any update after extended compile alarms.
Its log is preserved. The resource pilots use the supported
`--xla_gpu_enable_triton_gemm=false` policy with autotune level zero.

The fine microbatch 4/8 pilots share initial weights, optimizer and exact
physical time and geometry tapes. The trailing 64-update medians are
1.8481/1.6757 s. Peak active allocations are 9.49/17.66 GiB. Coarse
width 256/384 trailing medians are 0.4823/0.5538 s. The formal start's
independent CPU reconstruction differs by at most 3.64e-12 in network
parameters and exactly zero in the new SOAP state. Initial hashes and
execution flags are saved.

## Reproduction

At 15:43 Asia/Hong Kong the coarse stage completed all 20000 updates in
7170.81 in-process seconds. Its best native development mean was 7.3789%
at the fixed endpoint. The median update took 0.31386 s and 6400 new
geometries were generated. The fine stage started at step 20000 with a
native development mean of 7.0629%. All 1024 active draw IDs, CAD holes
and analytic areas were independently matched across the transition.
The final coarse weights and SOAP hashes match the fine source hashes.
The training-source SHA-256 records also match the current sources.

The superseded pre-18:23 plan allowed an optional fine continuation from
native-only progress and the remaining measured 10-hour budget. Require
native best error above 3.5% and at least 0.1 percentage-point improvement
in the latest 5000-step window. Use 2000–10000 further steps only when
the measured runtime permits, reserving 360 seconds for setup. This
qualification runs before checkpoint freezing and FEM scoring.
The user stop policy now fixes additional updates to zero regardless of this
counterfactual qualification.

The raw root stores `prepare.sh`, `probe.sh`, `probe-fine.sh`,
`choose-budget.py`, `train-multilevel.sh`, `finalize.sh`, and the width
and online JSON settings. All launch from the repository root with the
JAX environment and use independent output directories. The formal owner
waits for resource receipts before initializing the coarse model. The
fine stage loads the exact final coarse weights, SOAP and geometry-pool
receipt. The pool regenerates the active draw IDs with the fine quadrature.

The fine stage reached global update 25000 at 17:10, with native monitor
mean 6.4149% (1024: 2.8264%; 1031: 10.0034%). Warm updates are now about
0.95 seconds, below the resource-pilot forecast. No new-model FEM field
has been scored. The 34-case selection and any budget-qualified continuation
remain pending. Final figures also include six-case common-time FEM curves
and fixed 0.06 wall-band difference maps for the predeclared 1026/1028 cases.
The new plotting paths passed a layout/font smoke check using historical
arrays under `/tmp/spinodal-online-figure-smoke-n1p86r6r/`; these are not
current-run results.

### Fresh-directory replay

The following reproduces preparation, resource qualification and the final
fixed 20k/14k schedule. All external banks remain read-only. It starts a new random
network after the resource probes; no probe checkpoint initializes formal
training. The original budget receipt retains the original GPU rate forecast;
the replay uses its fixed step counts, independent of current GPU speed.

```bash
cd /root/nonlocal-pinn
source_study=reports/spinodal-online-cold-jvp-20261129
study=reports/spinodal-online-cold-jvp-reproduction
mkdir "$study"
for file in width-256.json width-384.json online-coarse.json online-fine.json \
            online-probe.json online-fine-probe.json selection-amendment.json \
            budget.json stop-after-base.json; do
  cp "$source_study/$file" "$study/$file"
done
for file in prepare.sh probe.sh probe-fine.sh train-multilevel.sh \
            choose-budget.py qualify-budget.py qualify.sh finalize.sh \
            plot-final.sh check-initialization.py; do
  sed "s|$source_study|$study|g; s|artifacts/spinodal_online_cold_multilevel_results.json|$study/results.json|g; /choose-budget[.]py/d" \
      "$source_study/$file" > "$study/$file"
done
STUDY_ROOT="$study" SOURCE_STUDY="$source_study" .venv/bin/python - <<'PY'
import hashlib,json,os
from pathlib import Path
source=Path(os.environ['SOURCE_STUDY'])/'training-source-hashes.json'
hashes=json.loads(source.read_text())
for name,expected in hashes.items():
    actual=hashlib.sha256(Path(name).read_bytes()).hexdigest()
    if actual!=expected:
        raise ValueError(f'Training source changed: {name}')
(Path(os.environ['STUDY_ROOT'])/'training-source-hashes.json').write_text(source.read_text())
PY
bash "$study/prepare.sh"
bash "$study/probe.sh"
bash "$study/probe-fine.sh"
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m docs.tasks.spinodal_online_validation prepare --study "$study"
bash "$study/train-multilevel.sh"
bash "$study/qualify.sh"
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python "$study/check-initialization.py"
bash "$study/finalize.sh"
bash "$study/plot-final.sh"
```

For plotting only, use the completed raw root and a fresh figure directory:

```bash
PYTHONPATH="/tmp/pino-pdf-audit:$PWD/scripts" .venv/bin/python -m docs.tasks.spinodal_online_plot \
  --study reports/spinodal-online-cold-jvp-20261129 \
  --output reports/spinodal-online-cold-jvp-20261129/figures-reproduction \
  --font /root/.local/share/fonts/pino/Helvetica.ttf \
  --pdffonts /tmp/pino-poppler-audit/usr/bin/pdffonts
```

The raw root contains every model, full SOAP state, online pool state,
per-update geometry/time tape, actual graph inputs, native validation array,
FEM prediction array and checkpoint-freeze receipt. Saved physical times are
0, 0.75, 1.5, 2.25 and 3. Overall FEM scores use equal-point pooled phase
relative L2 followed by the mean over geometries. Native checkpoint selection
uses the separately named physical-volume pooled phase norm. Regional FEM
scores use physical-cell volumes and the fixed physical wall width 0.06.

## /task-end

Completed: cold/rolling provenance, exact coarse-to-fine model and SOAP
transfer, full physical draw receipts, fixed34-case native selection,
three frozen six-case FEM audits, numerical metric recomputation and four
PDF/PNG figure pairs. No blocker or remaining experiment is queued.

Diff-level work: optional input-builder injection, dtype-preserving pool
replacement and restart receipts in `operator_online.py`; compact known-input
builder and rolling metric-cache integration in the research JVP trainer;
new native validation, final audit/selection and plotting helpers; focused
regression tests; stable README summary and machine-readable results.
Original defaults, old weights and external references are preserved.

Verification already completed: five tests in
`tests/test_confined_ch_operator_online.py`, three in
`tests/test_spinodal_compact_online.py`, independent fresh initialization,
all actual rolling/transfer receipts, reloaded native-monitor comparisons,
raw common-query FEM metric recomputation, and PDF/visual inspection.
The unchanged tests are not repeated. Changed analysis/plot modules passed
compilation; final `git diff --check` passed.
Memory updates: `docs/PROGRESS.md`, `docs/DECISIONS.md`, this task archive;
`docs/DEVELOPMENT.md` points to the completed record.
