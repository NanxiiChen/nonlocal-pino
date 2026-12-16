A geometry-conditioned operator predicts the growth of a corrosion pit around six smooth inert ceramic inclusions. Particle shapes and poses vary while the physical coefficients, reservoir and initial pit stay fixed.

## Current SOTA default

The default `train.py` entrypoint selects the six-particle, width-256 nonlocal model with rolling geometry and core/halo inputs. A cold 20,000-step run through this entrypoint, without an explicit configuration override, gives the following final-weight errors against 64 held-out local-FEM solutions:

| Phase mean | Concentration mean | Channel mean ± sample SD |
| ---: | ---: | ---: |
| 3.6965% | 4.4839% | **4.0902% ± 0.5483 pp** |

At 350 s, the current default has a mean terminal phase error of **6.5562%** on the same 64 geometries. [Per-geometry pooled and terminal phase errors](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/overview_phase_cohorts64.json).

Each channel's norm spans all space-time evaluation nodes. Channels are averaged within each sample, then samples are averaged equally. The standard deviation describes variation across these 64 samples, not repeated training seeds. Training took **42.72 min** on RTX PRO 6000 Blackwell; warm update median/mean were **102.36/114.84 ms**, with **20.32 GiB** peak active allocation. Process time includes compilation, input preparation and monitoring; the separate final test evaluation is excluded.

### Execution and reproducibility

The physical equations, forward nonlocal pair differences, five losses, Adam schedule and actual sampling stream retain the successful scheme. The default now uses exact fixed-linear field adjoints for parameter backpropagation: for \(y=Dv\), the field gradient is \(D^T\bar y\); repeated core extraction uses its corresponding selection-matrix transpose. Matrices are prepared only for the selected batch. This avoids the original atomic scatter accumulation in those reverse operations. Kernel autotuning is explicitly disabled; ordinary FP32 compilation and time JVP remain.

Repeated GPU updates exposed nondeterministic accumulation in the original path. Under controlled deterministic execution, current and historical sources produced identical 30-step model and optimizer states; no changed PDE or optimizer formula was found. A separate stale default import selected an older high-mobility 5 s case and has been corrected. The new default reproduces low error with identical cold states and complete sampling inputs. This is one paired initialization on the recorded environment, not a cross-seed/device guarantee, and the separate effects of autotuning and accumulation on final convergence were not quantified.

[Configuration, checkpoint, validation and execution provenance](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/ceramic_execution_validation.json).

## Setup and boundary data

The reactive region is \([0,1]\times[0,0.6]\) minus the ceramic interiors, or \(50\times30\,\mu\mathrm m\) in physical dimensions. Depth increases downward. The initial semicircular pit has radius \(6\,\mu\mathrm m\), and the reservoir mouth is at \(y=0\), \(|x-0.5|\leq0.055\) in normalized coordinates. It prescribes \(\phi=c=0\). The remaining walls are neutral and impermeable.

Each particle uses a smooth radial perturbation with modes 3–5, area normalization, aspect stretch and rotation. Equivalent radii range from 2.25 to \(3.75\,\mu\mathrm m\). Clearance, curvature and near-pit requirements screen layouts using geometry alone. The reservoir can exchange concentration, so global concentration is free to change.

<figure>
  <a href="assets/particle_corrosion2d-setup.png"><img src="assets/particle_corrosion2d-setup.png" width="1181" height="885" alt="Gray metal, blue electrolyte pit and six smooth ivory ceramic particles with dark outlines"></a>
  <figcaption>Ivory ceramic regions are excluded from the reactive domain. Particle positions, shapes and orientations vary; the initial pit and narrow reservoir mouth are fixed. <a href="assets/particle_corrosion2d-setup.pdf">Editable PDF</a>.</figcaption>
</figure>

## Governing equations and scaling

The KKS mixture uses \(h(\phi)=3\phi^2-2\phi^3\), \(g(\phi)=\phi^2(1-\phi)^2\), \(\Delta c=c_{Se}-c_{Le}\), and \(q=c-\Delta c\,h(\phi)-c_{Le}\). The dimensional phase and concentration laws are

$$
\begin{aligned}
\partial_t\phi&=L\,[\alpha_\phi\Delta_x\phi-\omega_\phi g'(\phi)
                    +2A\Delta c\,q h'(\phi)],\\
\partial_t c&=D\Delta_x q .
\end{aligned}
$$

The displayed case sets \(L_c=50\,\mu\mathrm m\), \(T_c=350\,\mathrm s\), and \(L=2\times10^{-9}\,\mathrm{m^3/(J\,s)}\). After substituting \(\mathbf x^*=\mathbf x/L_c\) and \(t^*=t/T_c\), the coefficient groups are

$$
\begin{aligned}
N_1&=2ALT_c=74.9, & N_2&=L\omega_\phi T_c=12.32,\\
N_3&=L\alpha_\phi T_c/L_c^2=0.00721, &
N_{\mathrm{CH}}&=DT_c/L_c^2=119 .
\end{aligned}
$$

The initial phase uses a tanh of signed radial distance from the pit and \(c_0=c_{Se}h(\phi_0)\) away from the mouth. At the mouth the prescribed values take precedence, including at the initial time.

## Nonlocal residual and loss

The raw network channels \(z,s\) supply the physical fields through the algebraic KKS map.

$$
\phi=\tfrac12(1+\tanh z),\qquad
c=c_{Le}s+\Delta c\,h(\phi),\qquad
q=c_{Le}(s-1).
$$

The concentration channel \(s\) is unrestricted. Positive \(D_\delta\) uses visible, symmetric edges with physical volumes. The regional graph excludes segments crossing ceramic interiors. Evaluating \(D_\delta q=c_{Le}D_\delta s\) exploits constant cancellation and reduces FP32 loss of significance.

$$
\begin{aligned}
r_{\mathrm{AC}} &= \phi_{t^*}+N_3D_\delta\phi+N_2g'(\phi)
                     -N_1\Delta c\,q h'(\phi),\\
r_{\mathrm{CH}} &= c_{t^*}+N_{\mathrm{CH}}c_{Le}D_\delta s .
\end{aligned}
$$

The objective uses absolute AC and CH residuals with unit prescales. Mouth phase, mouth concentration and initial-field errors give three soft terms. Scale the concentration parts of prescribed-data errors by \(c_{Le}\) before squaring. Inverse-L1 gradient-norm weights refresh every 25 updates. AC and CH train jointly, with the original physical residual despite the bounded phase output.

## Field evolution

The featured fixed-library Nonlocal PINO averages **3.3608% pooled and
6.2477% terminal phase error** on the 64 independent local FEM test geometries.

<figure>
  <a href="assets/case-coverage/ceramic-evolution.pdf"><img src="assets/case-coverage/ceramic-evolution.png" width="2007" height="824" alt="Predicted corrosion phase for test IDs 009, 060 and 030 at five times, with independent FEM front contours."></a>
  <figcaption>IDs 009, 060 and 030 rank first, 32nd and last in phase relative L² for the final 20,000-step Nonlocal PINO trained on a fixed library of 256 geometries. Ranking pools all material nodes and 11 saved times. Columns show 0, 70, 175, 280 and 350 s. Colors give predicted phase, dashed curves trace the FEM φ = 0.5 front, and each panel reports its instantaneous spatial error. <a href="assets/case-coverage/ceramic-evolution.pdf">Editable PDF</a> · <a href="https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_best_nonlocal_table_main.json">Checkpoint, ranking and scores</a>.</figcaption>
</figure>

The terminal phase gallery uses the same 20,000-step weights trained on 256 fixed geometries as the main figure.

<figure>
  <a href="assets/case-coverage/ceramic_fronts24.pdf"><img src="assets/case-coverage/ceramic_fronts24.png" width="2007" height="1133" alt="Terminal PINO phase fields for 24 randomly selected ceramic geometries with dashed FEM corrosion fronts."></a>
  <figcaption>At 350 s, color shows the predicted phase around six ceramic particles in beige. Dashed lines trace the independent FEM front at φ = 0.5. Samples 1–24 follow the draw order of a random selection from all 64 test geometries, without replacement (seed 42). The relative L² error uses all material nodes at 350 s with equal weight. <a href="assets/case-coverage/ceramic_fronts24.pdf">Editable PDF</a> · <a href="assets/case-coverage/front_samples.csv">Test IDs and errors (CSV)</a> · <a href="assets/spatial-method-phase-errors/phase-error-violins.pdf">Five-cohort phase violins</a> · <a href="https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_best_nonlocal_table_main.json">All 64 pooled and terminal scores</a>.</figcaption>
</figure>

The [earlier field gallery](assets/particle_corrosion2d.pdf) retains the original field-model checkpoint.

## References and comparisons

These historical field-model comparisons use the same four development geometries, excluded from the rolling training stream. Pooled errors use spatial quadrature and trapezoidal time weights over 11 saved snapshots. The independent local P1 FEM solver uses weak-form stiffness, lumped mass and sparse BDF integration. A first-geometry mesh refinement from spacing 0.01 to 0.0075 changes the local reference phase by 0.1007% pooled. The current default gives 2.9046% pooled / 5.4357% terminal phase error on this same development metric; its 64-case test above uses a different norm and cohort.

| Reference | Phase pooled / terminal | Concentration pooled / terminal |
| --- | ---: | ---: |
| Independent local P1 FEM | 2.933% / 5.757% | 3.566% / 6.871% |
| Direct production nonlocal solver | 1.450% / 2.781% | 1.763% / 3.278% |

The two references differ by 1.72–1.80% pooled phase over these four geometries. Terminal corroded-region IoU is 94.99% against FEM and 98.10% against direct nonlocal integration.

| Same-stream cold 20k comparison | Width 192 | Width 256 |
| --- | ---: | ---: |
| Local phase pooled / terminal | 3.091% / 5.985% | 2.933% / 5.757% |
| Warm held-update median | 49.06 ms | 62.94 ms |
| Complete training process | 23.35 min | 28.47 min |
| Peak active allocation | 15.66 GiB | 20.69 GiB |

Both width and Fourier feature capacity change, and the parameter shapes initialize separately. The table uses the final 20k model on the already-inspected development cohort.

## Spatial derivative comparison

This three-method comparison uses final 20,000-step neural weights and 64 common held-out geometries. **FEM PINO** replaces spatial differentiation with the assembled mass-normalized P1 weak operator \(M_L^{-1}K\); natural homogeneous Neumann data enter through the weak form. **FEM numerical reference** is the independent refined P1/BDF solver used for evaluation. It is not a trained model, and its trajectories do not enter training.

For each sample and physical channel, relative \(L^2\) is computed over all space-time evaluation nodes. The component violins keep phase and concentration separate; the table also reports their per-sample channel mean. These equally weighted node norms differ from the four-case volume/time-weighted development curves below. The original three comparison checkpoints are retained.

| Method | Phase mean | Concentration mean | Channel mean ± sample SD | Cold process time |
| --- | ---: | ---: | ---: | ---: |
| Nonlocal PINO | 3.8175% | 4.6205% | 4.2190% ± 0.5719 pp | 26.81 min |
| Local AD PINO | 32.2070% | 32.6060% | 32.4065% ± 0.6047 pp | 28.47 min |
| FEM PINO | 5.5535% | 6.5937% | 6.0736% ± 0.8166 pp | 21.01 min |

<figure>
  <a href="assets/particle_corrosion2d_component_convergence.png"><img src="assets/particle_corrosion2d_component_convergence.png" width="2007" height="708" alt="Phase and concentration development convergence for Nonlocal, Local AD and FEM PINO"></a>
  <figcaption>All 21 actual records, every 1,000 updates, averaged over four development geometries with volume/time-weighted norms. Thin solid lines retain raw means; thick lines show log-error LOWESS (span 0.30, six neighbors). Shading is an approximate pointwise 95% bootstrap interval for the smoothed geometry mean, enumerating all 256 resamples of four complete trajectories. This preserves temporal dependence; the small-cohort intervals are conditional on one training trajectory and do not measure cross-seed uncertainty, guarantee population coverage or correct smoothing/model-selection bias. <a href="assets/particle_corrosion2d_component_convergence.pdf">Editable PDF</a>.</figcaption>
</figure>

<figure>
  <a href="assets/particle_corrosion2d_component_distribution.png"><img src="assets/particle_corrosion2d_component_distribution.png" width="2007" height="708" alt="Separate phase and concentration error violins on64common FEM test geometries for three PINO methods"></a>
  <figcaption>Final 20k weights, all 64 test errors per physical channel, using unweighted full-space-time norms against the FEM numerical reference. Logarithmic axes show unscaled ratios; violins use log10-error Gaussian KDE, Scott bandwidth, three-bandwidth tails and dashed quartiles. The fitted tails are not additional samples. <a href="assets/particle_corrosion2d_component_distribution.pdf">Editable PDF</a>.</figcaption>
</figure>

The shared recipe uses width 256, Adam, rolling geometry/core-halo pools, and random times. These are seed-42 measurements on the same RTX PRO 6000 Blackwell Server Edition. Cold process time uses the parent timer from before process creation through exit, including imports, initialization, compilation, all updates, in-training evaluation, output writes and teardown. It excludes the separately launched final 64-sample evaluation. This replaces the earlier trainer-internal timings. [Exact timing provenance](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_training_wall_costs.json). The displayed nonlocal model uses the historical source and launch settings. The later execution diagnosis and validated default are documented above; this figure remains the original three-method comparison. The unsuccessful execution is retained in the [experiment record](https://github.com/NanxiiChen/nonlocal-pino/blob/main/docs/tasks/fem-weak-pino-comparison-plan.md). This is a finite single-initialization comparison, not a general method ranking. [Exact model, configuration, metric and figure provenance](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/ceramic_fem_comparison_publication.json).

## Time FiLM versus joint query

Both architectures use optimized time JVP. Time derivatives are computed at
the PDE core points, with field values retained on the full spatial stencil.
FiLM reuses spatial cross-attention to the domain and wall tokens across sampled times and
modulates each decoder layer. The joint model adds time to the attention query
and repeats cross-attention for every sampled time. Both Ceramic runs use the same adaptive causal weighting of the AC and CH residuals.

Both runs start cold on the same RTX PRO 5000 72 GB with seed 42, matched
training draws, and 20,000 updates. All 41 evaluations use
the same 64 local FEM test cases. The metric computes an equal-point
space-time relative L² norm per physical channel and sample, then averages
over phase, concentration and samples. The table uses the final checkpoint.

| Temporal architecture | Phase | Concentration | Channel mean | Complete cold wall time |
|---|---:|---:|---:|---:|
| Decoder FiLM | 3.6922% | 4.4737% | 4.0829% | 2855.894 s |
| Joint space-time query | 3.5969% | 4.3582% | 3.9775% | 10208.503 s |

<figure>
  <img src="assets/particle_corrosion2d_optimized_time_fusion_convergence.png" width="1003" height="708" alt="Optimized JVP convergence for FiLM and joint space-time queries" loading="lazy">
</figure>

Thin lines show the measured means and thick lines show log-LOWESS trends.
Shading gives the pointwise 95% bootstrap interval over the 64 case
trajectories for this training seed. Wall time includes startup, compilation,
training, in-training evaluation, final saves and process exit.
[Editable PDF](assets/particle_corrosion2d_optimized_time_fusion_convergence.pdf) · [Combined convergence figure with Electropolish](index.html#film-vs-joint-convergence) · [Checkpoints, metrics and reproduction record](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_core_jvp_fusion_figures.json).

## Time-derivative accuracy

### Full time grid at each optimizer update

Five runs started from the same initialization (seed 42) and trained for
20,000 updates on one RTX 4090. JVP sampled 32 continuous times per update.
Each BDF2 run used every positive endpoint of its 16-, 32-, 64- or
128-interval grid, with backward Euler on the first interval. For each of
64 held-out geometries, we computed a relative \(L_2\) error for each field
over all local FEM nodes and 11 times from 0 to 350 s, then averaged the
phase and concentration errors equally.

JVP reached 3.9242% mean error in 83.95 minutes. BDF2-16 and BDF2-32
finished sooner, with mean errors of 33.2100% and 32.7322%. BDF2-64
was the most accurate discrete run at 4.0844% in 110.87 minutes.
Refining to 128 intervals took 202.70 minutes and gave 4.1735%.

<figure id="full-grid-training-time" class="wide-figure">
  <a href="assets/melting_ceramic_full_grid_time_log.pdf"><img src="assets/melting_ceramic_full_grid_time_log.png" width="2007" height="744" alt="JVP has the lowest mean error in both studies. It is fastest for ice melting. For ceramic corrosion, BDF2-16 and BDF2-32 finish sooner but have much larger errors." loading="lazy"></a>
  <figcaption>Panel (b) shows the 64 ceramic corrosion errors at each run’s wall time, including setup, compilation and monitoring. Both axes are logarithmic. Dashed lines mark the quartiles. Panel (a) shows the separate <a href="ice-melting.html#full-grid-training-time">ice melting study</a>. <a href="assets/melting_ceramic_full_grid_time_log.pdf">Editable PDF</a> · <a href="assets/ceramic-full-grid-time-figure.json">Ceramic corrosion data</a>.</figcaption>
</figure>

### 32 sampled times per optimizer update

In the earlier study, each BDF2 update drew 32 positive endpoints with
replacement from a uniform grid of 25, 50, 100, 150 or 200 intervals.
JVP sampled 32 continuous times per update.

<figure>
  <a href="assets/particle_corrosion2d_time_derivatives.png"><img src="assets/particle_corrosion2d_time_derivatives.png" width="2007" height="755" alt="Log-scale distributions of final relative L2 errors for JVP and BDF2, alongside paired ratios to JVP for 50–200 intervals" loading="lazy"></a>
  <figcaption>Final 20,000-update weights on the same 64 local FEM geometries. Each sample
contributes the mean of its phase and concentration relative L² errors over
the full space-time evaluation set. Panel (a) shows the six original
distributions. Panel (b) divides each finer BDF2 run's error by the JVP error
for the same test geometry. The red line at 1 marks equal error. Both vertical axes
are logarithmic and internal dashed lines mark the quartiles. <a href="assets/particle_corrosion2d_time_derivatives.pdf">Editable PDF</a>.</figcaption>
</figure>

BDF2 with 50–200 intervals reaches mean errors of 4.15–4.34%, compared with
3.95% for JVP. The 100-interval group has the lowest median paired ratio, 1.049.
The 25-interval group reaches 31.98% mean error.
[Per-sample accuracy data](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/ceramic_time_derivative_accuracy.json).

## Fixed geometry library and training stability

The 20,000-update study compared four nested geometry libraries with two online
rolling runs. Every run used width 256, Adam, adaptive causal weighting and
refreshed spatial cores and halos. At each evaluation, all runs used the same
64 local-FEM geometries held out from the training inputs. The table reports
the final checkpoint and the sample standard deviation of the channel mean.

| Geometry sampling | Phase | Concentration | Channel mean ± sample SD |
|---|---:|---:|---:|
| Fixed, 32 | 4.1560% | 4.9679% | 4.5620% ± 0.8216 pp |
| Fixed, 64 | 3.7566% | 4.5345% | 4.1456% ± 0.5635 pp |
| Fixed, 128 | 3.4831% | 4.2214% | 3.8523% ± 0.5028 pp |
| Fixed, 256 | 3.3608% | 4.0743% | 3.7175% ± 0.4741 pp |
| Rolling, seed 42 | 3.5760% | 4.3319% | 3.9539% ± 0.5363 pp |
| Rolling, seed 44 | 3.6320% | 4.4045% | 4.0182% ± 0.5089 pp |

<figure>
  <a href="assets/particle_corrosion2d_library_size_error.png"><img src="assets/particle_corrosion2d_library_size_error.png" alt="Final channel errors for four fixed geometry libraries and two rolling runs" loading="lazy"></a>
  <figcaption>Each sample contributes the mean of its phase and concentration space-time errors. The shaded band spans one sample standard deviation across the 64 FEM geometries. <a href="assets/particle_corrosion2d_library_size_error.pdf">Editable PDF</a>.</figcaption>
</figure>

The fixed-library mean fell from 4.5620% to 3.7175% as the library grew from
32 to 256 geometries. The seed-42 rolling run sampled 380 distinct geometries
through 64 slots. All fixed sizes used seed 42. The 32-geometry run restarted
cold on an RTX 4090 after a disconnect. The other fixed runs and seed-42 rolling
run used an RTX 4080 SUPER. The seed-44 rolling run used an RTX 4090.
[Final per-geometry errors and figure provenance](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/ceramic_library20k_results.json).

A matched seed-44 repeat on both GPUs extended the rolling runs from 20,000 to
30,000 updates, preserving the optimizer and sampling state. On the same 64 FEM
geometries, the mean fell from **4.0182% to 3.8433%** on the RTX 4090 and from
**4.1818% to 3.9129%** on the RTX 4080 SUPER. On the 4090, 56 of 64 geometries
improved. Cold states and sampled inputs matched across devices, which used
different drivers. [Per-device and per-case results](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/ceramic_gpu_repeat_results.json) · [Continuation checks](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/ceramic_rolling30k_results.json).

## Implementation and reproduction

| Component | Selected setting |
| --- | --- |
| Network | Two point streams, width 256, four heads, two spatial cross-attention blocks, three time-FiLM layers |
| Spatial work | Target mesh spacing 0.015, horizon 0.026, 256 sampled cores, complete halo |
| Samples per update | 4 geometry draws and 32 freshly sampled times |
| Online pool | 64 geometry slots, four CPU workers, geometry and spatial payloads refreshed on separate schedules |
| Optimizer | Adam, 20,000 cold updates, initial \(10^{-3}\), halve every 3,000 updates, floor \(10^{-5}\), ordinary FP32 |
| Parameter gradients | Fixed-linear field adjoints; `nl.adjoint=dense_fixed`; `train.autotune_level=0` |

Prepare the initial known-input bank and independent local reference from the explicit six-particle recipe. The [repository run guide](https://github.com/NanxiiChen/nonlocal-pino/blob/main/examples/particle_corrosion2d/README.md#run-the-documented-case) gives the preview, input preparation and local/native qualification commands. Then train from the repository root.

~~~bash
source .venv/bin/activate
XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 \
python -m examples.particle_corrosion2d.train \
  --inputs /path/to/input-bank --reference /path/to/local-reference \
  --output /path/to/new-run
~~~

Omitting `--config` selects the current SOTA through `configs/train_default.py`. The explicit preset is `configs/train_physical_spaced_w256_fixed_adjoint.py`; historical presets remain available for reproducing their saved runs. Omit `--seed` for a fresh initialization, or supply it deliberately for replay. New runs save execution settings and package/device information in `execution.json`.
