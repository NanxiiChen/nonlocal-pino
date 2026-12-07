# Coupled channel training with natural scalar no-flux walls

## Goal and acceptance

Train the rolling random-wall Nonlocal PINO from scratch for 20,000 updates with wall and outlet zero scalar diffusive flux encoded by its nonlocal spatial operator. Preserve the physical inlet data, open advective outlet, hydrodynamic boundary conditions and continuous-time JVP. Verify the discrete flux mechanism and compare the new checkpoint to the published explicit-boundary model at matched updates and on the same 64 frozen held-out FEM geometries. Report even an accuracy regression.

## Baseline and resources

The published width-192, seed-42 model used eight geometries and 36 time samples per update. One RTX PRO 6000 Blackwell 96 GB took 9.18 hours including startup and teardown, reaching 83.50 GiB peak active memory. Its per-case held-out scores and checkpoint provenance are in `artifacts/channel_three_method64.json`. The old development monitor sampled one fixed geometry at steps 0, 500, …, 20,000. Its phase errors and held-out mean phase error measure different cohorts.

The current host has two RTX 6000D GPUs with 85,651 MiB total each and 85,043 MiB initially available. Use synchronized data parallelism for one model, retaining global batch/time quadrature. Select the time microbatch after measuring active memory and real step times. The study root is `/root/autodl-tmp/tf-logs/channel-natural-neumann-20261207-01`.

## Completed experiment

The cold 20,000-update training and all evaluations completed successfully. The two GPUs shared each global batch of eight geometries and 36 physical times. The active memory peaked at 74.43 and 74.37 GiB. The median sampled utilization was 100% on each card. The full training process took 17,144.61 s (4.76 h), with a warm-step mean of 0.8404 s. The published single-PRO-6000 run took approximately 9.18 h. The hardware and the scalar objective differ between those timings.

### Independent FEM on the 64 reserved geometries

| Field | Explicit mean | Natural mean | Natural minus explicit (pp) | Improved |
|---|---:|---:|---:|---:|
| Phase | 1.7173% | 1.6717% | −0.0456 | 35/64 |
| Joint velocity | 1.5754% | 1.8286% | +0.2532 | 0/64 |
| Pressure | 7.5439% | 10.0961% | +2.5522 | 9/64 |
| Chemical potential | 16.3999% | 16.5849% | +0.1850 | 35/64 |

The natural checkpoint's phase error ranges from 0.9853% (sample 13) to 2.6938% (sample 54). The largest paired phase improvement is 0.6403 pp (sample 11), and the largest regression is 0.5696 pp (sample 31). The paired 95% bootstrap interval for the phase mean change is [−0.103, +0.013] pp with both weights held fixed. This study uses one training seed. Pressure and velocity favor the explicit model on this cohort. Chemical-potential FEM time refinement is appreciable, around 12% in the published cohort checks.

### Matched training steps

The initial model, complete SOAP state and 20k sampling archive were byte-identical across runs. All 798 rolling input draws matched, with zero test-set overlaps. The 41 evaluations use the same independent development FEM geometry and physical coordinates. Phase uses the 13 stored times; velocity, pressure and chemical potential use the 12 positive times.

| Step | Phase, explicit / natural | Velocity | Pressure | Chemical potential |
|---:|---:|---:|---:|---:|
| 5,000 | 3.38 / 3.69 | 2.93 / 3.00 | 5.07 / 4.03 | 21.66 / 20.99 |
| 10,000 | 2.61 / 3.29 | 1.82 / 2.27 | 6.24 / 4.18 | 14.98 / 14.91 |
| 15,000 | 2.04 / 2.55 | 1.45 / 1.84 | 3.64 / 2.17 | 11.71 / 11.88 |
| 20,000 | 1.45 / 1.57 | 1.33 / 1.59 | 4.67 / 3.65 | 11.67 / 11.32 |

All entries are percentages. The pressure ranking on the single development channel was reversed on the 64 held-out cases. The separate raw-field implementation matched all 512 model–geometry–field scores to within \(5.6\times10^{-17}\) in fractional units. The final checkpoint SHA-256 is `91b9fbded69e3ed4676ab71d37571fb87e87ea899234673f571641da71d26420`.

### Wall physics and implementation checks

The 16 initial and 798 rolling graphs applied the regional Laplacian to all 15,552 free scalar control volumes, with zero exterior wall/outlet conductance and a fixed inlet reservoir. Across the recorded graphs, neighbor counts ranged from 20 to 124, and 188–339 occluded chords were removed per geometry. All 201 logged training-loss records contained five terms (phase, chemical, both momentum components, outlet traction). No evolved FEM samples entered optimization.

On the final network values for the development channel, the free-domain diffusive operator integral equaled the two inlet exchange contributions to within \(1.05\times10^{-15}\) in FP64 across five times. A separate CPU JVP check evaluated the learned continuous field at 512 independent midpoints per sidewall at times 0.5, 1.5, 3, 4.5 and 6. Across both walls, weighting by arc length and giving each time equal weight, the explicit/natural RMS phase normal derivatives were 0.02062/0.23086. The RMS diffusive fluxes were 0.0001961/0.0018637. The two checks measure graph exchange and classical wall derivatives respectively.

The method is opt-in. Retain the explicit recipe as the production baseline for coupled accuracy and the natural recipe as a verified discrete-flux comparison. [Results, provenance and output hashes](../../../artifacts/channel_natural_neumann20k.json).

## Preflight evidence

Verified the old checkpoint, its configuration and all 128 held-out FEM file/gate hashes. The old training, monitoring and reserved inputs contain 818 distinct FP32 geometry fingerprints, disjoint from the 64 final test geometries. See `preflight.json` in the study root.

The full old-operator B8 × Nt36 double-GPU control matched the historical first loss, 23.4669589996. The new operator's single-versus-sharded gradient differed by \(1.79\times10^{-7}\) in relative L2 on the small CPU grid. Eight new full-grid GPU preflight updates with four geometries and all 36 physical times per card passed. Warm median 0.85606 s, peak active memory 74.36 / 74.37 GiB; the first update including compilation took 263.1 s. See `probes/legacy-dual-18.json`, `probes/natural-dual-gradient.json` and `probes/natural-dual-36.json`. The old checkpoint reproduced all 256 published held-out errors exactly with the new comparison script as a self-control.

On the nominal mapped channel, the manufactured field \(\cos(2\pi y/H)\) obeys zero normal derivative along the straight sidewalls. Restrict to straight segments farther than one horizon from an end plane or curved segment. Compare the graph output to the analytic Laplacian using physical trapezoidal area weights in each region. At \(\delta=0.075\) the regional graph gives a 0.42% bulk error, 17.86% within one horizon of the wall, and 50.21% on the wall row. The older moment-corrected rows give 0.49%, 0.50% and 1.21% respectively. Halving of the even normal second moment at a straight boundary is expected for the unextended regional integral. This measures a local strong derivative, while antisymmetric exchanges enforce the nonlocal flux budget. The maximum discrepancy between the independently summed free-domain diffusion and all inlet exchanges was \(1.1\times10^{-16}\) on two nonconstant fields. Details in `straight-wall-manufactured.json`. Neither check predicts the network's FEM accuracy.

## Reproduction

Use a fresh study directory for a new run. The recorded `owner.py` scheduled these stages. The study root contains the original `preflight.json` baseline manifest. The monitor command can also run while the trainer is active with `--watch-seconds 30`. Add `--plot` in the plot environment with Helvetica and PyMuPDF.

```bash
cd /root/nonlocal-pinn
source .venv/bin/activate
study=/root/autodl-tmp/tf-logs/channel-natural-neumann-replay
CUDA_VISIBLE_DEVICES=0,1 XLA_CLIENT_MEM_FRACTION=.98 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  JAX_COMPILATION_CACHE_DIR="$study/probes/jax-cache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -u -m examples.channel_nsch2d.train \
  --config=examples/channel_nsch2d/configs/train_operator_natural_neumann_dual.py --seed=42 \
  --config.log.log_dir="$study" --config.log.run_name=training --config.train.microbatch.size=36
python -m scripts.compare_channel_wall_training --run "$study/training" --output "$study/monitor"
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.evaluate_channel_wall64 \
  --run "$study/training" --output "$study/final64"
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m examples.channel_nsch2d.diagnose_phase \
  --run "$study/training"
cp /root/autodl-tmp/tf-logs/channel-natural-neumann-20261207-01/preflight.json "$study/preflight.json"
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m scripts.measure_channel_wall_traces --study "$study" --arm explicit
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m scripts.measure_channel_wall_traces --study "$study" --arm natural
```

The original output directory contains `training/model_final.eqx`, `monitor/matched-development.{csv,pdf,png}`, `final64/{heldout64.json,paired-heldout64.csv,predictions.npz}`, `independent-final64.json`, `wall-traces/paired.csv` and `training/phase-balance.json`. The comparison and wall-trace tools run independently of training. The targeted tests covered four new regional-operator and coupled-loss checks and nine integral/rolling-input regressions.
