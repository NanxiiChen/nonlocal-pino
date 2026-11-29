# Confined Spinodal spatial graph and continuous-time JVP control

The two direct solvers and the original continuous-time full-field PINO
were compared on the same six reserved FEM cases 1025–1030. The FEM
comparison uses per-geometry equal-query pooled relative L2 of the phase.
Geometry, analytic initial field, \(\beta=1\), \(\epsilon=0.06\),
\(M=0.02\), visible quadratic kernel shape, and physical time 0–3
were fixed. Cases 1024 and 1031 were available for development only.

## Training design and measured setup

The graph-only banks contain the same 1024 indexed training geometries.
The frozen new Cartesian cut-cell spacing is 0.012 with horizon 0.016
and section quadrature order 32. Across the bank this gives 3976–4443
real nodes and at most 7 neighbors. The 0.008/0.005 graph was integrated
directly on all nodes as a separate high-resolution check. It averaged
1.3240% across the six reserved FEM cases and took 151–182 s per geometry.
Its tighter BDF witness on 1028 changed the pooled phase by 2.04e-8
percentage points. A dense metric for the corresponding 1024-case bank
would take about 2.50 TB in FP32.

Both 2000-update arms start from the same existing historical step-50000
weights and SOAP state. Each update uses 16 sampled geometries and
16 positive collocation times, with gradients accumulated in groups
of four geometries. Model inputs, hard initial phase, hard volume
mass projection, and continuous query remain those of the original
width-256 architecture. The corrected graph weights appear in the
nonlocal chemical potential and its divergence. The time derivative comes
from the existing JAX JVP. Only the nonlocal PDE residual contributes to
the optimizer, with the original stable resolvent now applied sparsely.
Neither input bank supplies evolved fields. The FEM and native trajectories
enter evaluation only. Both new arms use a fixed indexed geometry bank.
The archived pretraining used an online rolling bank.

The exact sparse residual action and its adjoint matched the original
dense FP64 witnesses to about 1.7e-13. The dense/sparse GPU FP32
objective and gradient relative differences were 5.66e-6 and 3.38e-5.
The 2000 × 16 geometry draws and 2000 × 17 physical time draws, including
the shared leading time zero, match elementwise between the two arms.
The pair ledger checks initial model and optimizer hashes and common
model and physics settings.

The equal-budget old and compact arms took 944.53 and 1580.30 seconds on
the RTX 5090 D. Their median warm updates took 0.292 and 0.546 seconds.
Their native development errors at the matched endpoint were 3.9040%
and 4.9048%, respectively. Because the compact score exceeded the
predeclared 3.5% threshold, it ran 4000 additional updates from the exact
step-52000 weights and optimizer, in 2387.30 seconds. It selected
step 56000 using only native development trajectories. The development
native mean was 3.7423%, with 1.8794% on 1024 and 5.6051% on 1031. The
compact continuation took 3967.60 seconds end to end across both training
stages. Its peak active GPU allocation was 4.91 GiB. The reported time
starts at the existing 50k checkpoint.

## FEM acceptance and longer budget

| Geometry | Historical +2k | Compact +2k | Compact +6k | Compact +15k |
|---|---:|---:|---:|---:|
| 1025 | 33.45% | 7.87% | 5.61% | 4.76% |
| 1026 | 40.10% | 10.86% | 9.37% | 8.76% |
| 1027 | 22.28% | 4.12% | 3.25% | 2.81% |
| 1028 | 40.98% | 5.74% | 5.45% | 5.44% |
| 1029 | 29.78% | 9.97% | 7.66% | 6.62% |
| 1030 | 22.35% | 3.21% | 2.86% | 2.80% |
| Mean | 31.49% | 6.96% | 5.70% | 5.20% |
| Below 5% | 0/6 | 2/6 | 2/6 | 3/6 |

The +6k arm is 9.62% and 8.56% from its own direct nonlocal trajectories on
1026 and 1029, compared with 2.79% and 2.16% for the direct graph versus
FEM. Additional training now targets the remaining fitting error. All
first audit endpoints preserve volume-weighted mass to 2.50e-8 and their
graph free energy decreases at the saved times.

The longer arm ran from the exact step-56000 weights and optimizer through
step 68000 after the first FEM acceptance missed the 5% target. The same
graph, objective, optimizer, bank and time sampler were used for all 12000
additional updates. The two native development trajectories selected step
65000, with 3.3705% mean native error. The freeze receipt was written before
reusing the same six FEM geometries for the second acceptance. Their data
helped decide whether to spend more updates and supplied no labels or
checkpoint-selection scores. The first acceptance is retained as
`fem-qualification-56k.json` in the study directory.

Reaching step 65000 took 9085.59 seconds from the existing 50k checkpoint.
The complete compact schedule through step 68000 took 10725.51 seconds on
the RTX 5090 D. The additional 12000-update process took 6757.90 seconds
with 0.537 seconds per warm update and 4.91 GiB peak active allocation.
The compact +15k endpoint's mean FEM error is 5.1992% and the worst is
8.7580%. Its mass drift is at most 2.96e-8 and its graph energy decreases at
every saved interval. The 1026 and 1029 native-fit errors remain 9.16% and
7.40% on the shared FEM coordinates. The +6k to +15k gain is 0.50 percentage
points. In the strict equal-update graph swap, the gain is 24.53 percentage
points across these six cases and each case improves. The lowest verified
mean approaches 5% and three cases exceed that target.

Use the 0.016/0.012 compact graph with continuous-time JVP for the next
pure-physics PINO run. The +6k budget took about 66 minutes after the
historical checkpoint and obtained 5.70%. Use the selected +15k checkpoint
for the lowest measured FEM mean. The exact 5% target remains open for the
hard geometries, whose current phase gap is predominantly network fit.
This comparison uses one initial model and optimizer state and one seed.

## Compact direct controls

All eight independent candidate integrations and their same-horizon
spatial and temporal refinements passed. The equispaced interior stencil
has four real neighbors and exact leading second moment \(2I\) after
one global scalar multiplier, 1.323864558549773. Its truncated-horizon
trace divided by four has median 0.8514–0.8755 across the eight geometries.
Use the visible kernel, analytic cut-cell area weights and the same
regional zero-flux graph assembly at both resolutions. In the six reserved
cases, the mean area-weighted phase errors are 2.0324% in the interior,
2.0836% in the fixed 0.06 wall band, and 2.4436% near holes.

At fixed horizon 0.016, reducing spacing from 0.012 to 0.008 changed the
eight trajectories by 0.85–2.14 percentage points after common FEM
normalization. On the finer grid the FEM gap increased in all eight,
so the recommended compact graph is a calibrated pair of horizon and
spacing. Tightening BDF on the same compact grid changed the phase by
at most 2.14e-8 percentage points. Baseline-to-candidate improvements
are 20.37–40.79 percentage points. Maximum compact mass drift is 1.10e-13
and all eight energies decreased at the stored times. Full-area
positive-time chemical potential averages 1.99% on the six. Compact direct
runs took 5.71–6.68 s per case, excluding FEM generation.
The per-geometry graph checks have maxima 4.44e-16 for absolute weighted
exchange residual, 1.41e-11 for the constant residual, and 1.55e-15 for
the weighted conservation residual. The original development horizon
controls showed 23.42% and 45.91% on the refined 0.11 horizon, falling to
8.29% and 20.11% at the same nominal grid size when the horizon was 0.06.
The independent wall diagnostic identifies regional truncation as a
larger near-wall effect than suppressing through-hole pairs. The compact
graph continues to use volume-weighted symmetric exchange at both walls.

The regional curves and same-color-scale signed maps passed vector PDF,
embedded Helvetica and 5–7 pt checks and were inspected visually. They
are in `direct-figures-complete/`. The data are in `compact-audit.json`.

| Geometry | Historical 0.11 / 0.035 | Prior 0.04 / 0.014 | Compact 0.016 / 0.012 | Fixed-horizon refinement 0.016 / 0.008 | Fine 0.008 / 0.005 |
|---|---:|---:|---:|---:|---:|
| 1024 | 21.83% | 5.15% | 0.96% | 1.70% | 0.95% |
| 1025 | 31.98% | 9.40% | 2.20% | 3.03% | 1.15% |
| 1026 | 41.22% | 11.58% | 2.79% | 3.77% | 1.71% |
| 1027 | 22.22% | 6.20% | 1.82% | 2.23% | 1.23% |
| 1028 | 41.56% | 11.61% | 1.85% | 3.74% | 1.78% |
| 1029 | 31.42% | 8.77% | 2.16% | 2.92% | 1.20% |
| 1030 | 21.97% | 5.66% | 1.60% | 1.88% | 0.87% |
| 1031 | 43.52% | 13.06% | 2.72% | 4.25% | 1.83% |
| Six held out | 31.73% | 8.87% | 2.07% | 2.93% | 1.32% |

All columns use each geometry's pooled equal-query phase relative L2
against the verified FEM. The fine column combines the fresh six-case control
with the two original development endpoints that qualified the fine graph in the
[earlier study](spinodal-five-percent-training-feasibility.md).
The [original horizon study](spinodal-direct-horizon.md) records the
fixed-horizon 0.11 mesh test, matched-spacing 0.11 to 0.06 change, visible
quadratic graph moment audit, and the continuous near-wall truncation analysis.

## Exact reproduction

Run in the repository root using the same external FEM bank, native
bank, and warm checkpoint. These commands copy the retained launchers
to a new study path. The input banks and historical runs are read-only.

```bash
cd /root/nonlocal-pinn
source_study=reports/spinodal-spatial-only-bdf-20261123
study=reports/spinodal-spatial-only-bdf-reproduction
prior=reports/spinodal-direct-horizon-20261122/results.json
native=/root/autodl-tmp/data/confined_ch2d/operator_geometry_smallscale10_1024_v1
python_bin=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS=--xla_gpu_autotune_level=0
mkdir "$study"
for launcher in launch.sh launch-jvp-inputs.sh launch-compact-refinements.sh \
                launch-jvp-paired-2k.sh extend-jvp-if-needed.sh finalize-jvp-comparison.sh \
                launch-jvp-long.sh; do
  sed "s|$source_study|$study|g" "$source_study/$launcher" > "$study/$launcher"
done
cp "$source_study/qualify_pair.py" "$study/"
for index in {1024..1031}; do
  mkdir -p "$study/historical-full/$index"
  ln -s "$native/case_$index/reference.npz" "$study/historical-full/$index/fields.npz"
done
bash "$study/launch.sh"
bash "$study/launch-jvp-inputs.sh"
bash "$study/launch-compact-refinements.sh"
bash "$study/launch-jvp-paired-2k.sh"
bash "$study/extend-jvp-if-needed.sh"
bash "$study/finalize-jvp-comparison.sh"
bash "$study/launch-jvp-long.sh"
"$python_bin" -m docs.tasks.spinodal_spatial_jvp_results --study "$study" --prior "$prior" \
  --result "$study/spinodal_jvp_spatial_only_results.json" --follow-up-freeze "$study/fem-long-freeze.json"
PYTHONPATH="/tmp/pino-pdf-audit:$PWD/scripts" "$python_bin" -m docs.tasks.spinodal_spatial_jvp_figures \
  --direct "$study/compact-audit.json" --prior "$prior" --output "$study/figures" \
  --results "$study/spinodal_jvp_spatial_only_results.json" \
  --font /root/.local/share/fonts/pino/Helvetica.ttf --pdffonts /tmp/pino-poppler-audit/usr/bin/pdffonts
```

The direct phase references and images use the five common physical
times 0, 0.75, 1.5, 2.25 and 3. The positive-time chemical plots omit
the initial snapshot. All figures use the saved FEM centroid positions,
fixed CAD region masks and original triangle colors per evaluated cell.

## Verified outputs and changed files

The [recomputed score summary](../../../artifacts/spinodal_jvp_spatial_only_results.json)
links both freeze receipts, direct controls, training records and individual
FEM audits. The raw root is `reports/spinodal-spatial-only-bdf-20261123/`.
The common-time phase and positive-time chemical error curves, signed
interior and wall-band maps, and PDF inspection records are in
`figures-follow-up/`. The final predictor is
`jvp-long-cartesian/best-native.eqx`. The saved model and optimizer pairs
at 64000 and 66000 bracket the selected step for replay or continuation.

Research code and artifacts added for this task include the sparse
resolvent, graph-only bank builder, JVP trainer, FEM auditor, final
score verification and plot generation under `docs/tasks/`, and the
machine-readable summary under `artifacts/`. The example README links this
archive. Project memory was finalized in `docs/PROGRESS.md`,
`docs/DECISIONS.md`, and this archived task. The output reports were checked
against the common physical FEM queries and the frozen SHA-256 weights.
The four figure pairs passed vector, embedded-font and size checks, and
their previews were inspected. Focused Python compilation and repository
whitespace checks passed.
