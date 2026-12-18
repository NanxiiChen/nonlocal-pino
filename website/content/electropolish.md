The operator maps a random rough metal–electrolyte interface to coupled phase and concentration trajectories. The geometry, material coefficients and boundary drive stay fixed.

## Setup and boundary data

The dimensionless rectangle is \([0,1]\times[0,0.5]\). The upper boundary prescribes electrolyte \((\phi,c)=(0,0)\), the lower boundary prescribes metal \((1,1)\), and the side walls close transport. A six-mode random height function generates a polyline interface. The initial diffuse phase uses its signed segment distance, positive below the profile, and \(c_0=c_{Se}h(\phi_0)\). Initial endpoint slopes are preserved.

<figure>
  <a href="assets/electropolish2d-setup.png"><img src="assets/electropolish2d-setup.png" width="1181" height="685" alt="Gray metal and blue electrolyte separated by a randomly generated initial interface"></a>
  <figcaption>One prescribed initial interface. The rectangle and top, bottom and side boundary conditions are shared by all samples. <a href="assets/electropolish2d-setup.pdf">Editable PDF</a>.</figcaption>
</figure>

## Governing equations and scaling

With \(\Delta c=c_{Se}-c_{Le}\), set

$$
h(\phi)=3\phi^2-2\phi^3,\qquad
g(\phi)=\phi^2(1-\phi)^2,\qquad
q=c-\Delta c\,h(\phi)-c_{Le}.
$$

The chemical free energy \(Aq^2\) gives the phase driving force \(2A\Delta c\,q h'(\phi)\) at fixed \(c\). The gradient and double-well terms give \(\alpha_\phi\Delta\phi-\omega_\phi g'(\phi)\). With \(L_c=100\,\mu\mathrm m\), \(T_c=5\,\mathrm s\), \(\mathbf x^*=\mathbf x/L_c\) and \(t^*=t/T_c\), the local equations are

$$
\begin{aligned}
\phi_{t^*}&=N_3\Delta^*\phi-N_2g'(\phi)+N_1\Delta c\,q h'(\phi),\\
c_{t^*}&=N_{\mathrm{CH}}\Delta^*q,
\end{aligned}
$$

where \(N_1=2ALT_c\), \(N_2=L\omega_\phi T_c\), \(N_3=L\alpha_\phi T_c/L_c^2\), and \(N_{\mathrm{CH}}=DT_c/L_c^2\).

## Nonlocal residual and loss

The bounded phase and unrestricted liquid concentration are mapped to the total concentration using the algebraic KKS mixture. Apply the graph to the physical phase and to \(q\).

$$
\begin{aligned}
r_{\mathrm{AC}}&=\phi_{t^*}+N_3D_\delta\phi+N_2g'(\phi)
                       -N_1\Delta c\,q h'(\phi),\\
r_{\mathrm{CH}}&=c_{t^*}+N_{\mathrm{CH}}D_\delta q .
\end{aligned}
$$

Mean absolute PDE residuals and three physical MSE terms (initial, top and bottom) give five losses. Inverse parameter-gradient norms balance these terms. The side walls use regional no-exchange closure, including for input profiles with incompatible initial normal slopes. The local-AD control enforces its side-wall derivatives through an additional positive-time penalty.

## Field evolution

<figure>
  <a href="assets/electropolish2d.pdf"><img src="assets/electropolish2d.png" width="2007" height="775" alt="Predicted phase for interfaces 39, 24 and 56 over five times with local FD101 interface contours"></a>
  <figcaption>Inputs 39, 24 and 56 rank first, 32nd and last among 64 test interfaces for the final 15,000-step Nonlocal PINO with decoder FiLM and full time JVP. Ranking uses equal-point phase relative L² across all 21 times. The five displayed times span 0–5 s. Colors give predicted phase, dashed curves trace the local FD101 φ = 0.5 interface, and panel labels give instantaneous spatial phase errors. <a href="assets/electropolish2d.pdf">Editable PDF</a> · <a href="https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_best_nonlocal_table_main.json">Checkpoint, ranking and scores</a>.</figcaption>
</figure>

The terminal fields, interface histories and per-sample errors use the same 15,000-step decoder-FiLM weights as the main figure.

<figure>
  <a href="assets/case-coverage/electropolish2d-terminal24.pdf"><img src="assets/case-coverage/electropolish2d-terminal24.png" width="2007" height="992" alt="Predicted terminal phases for 24 electropolishing profiles with dashed FD interface contours."></a>
  <figcaption>At 5 s, color shows the PINO phase and dashed lines trace the local FD101 contour at φ = 0.5. Samples 1–24 span evenly spaced positions in the 64 sorted test IDs. Each relative L² error compares the phase with FD101 at all 101 × 51 grid points at 5 s. <a href="assets/case-coverage/electropolish2d-terminal24.pdf">Editable PDF</a> · <a href="assets/case-coverage/electropolish2d-terminal24.csv">Profile IDs and errors (CSV)</a> · <a href="assets/case-coverage/electropolish2d-terminal24.json">Field sources</a>.</figcaption>
</figure>

<figure>
  <a href="assets/case-coverage/electropolish2d-interface-evolution.pdf"><img src="assets/case-coverage/electropolish2d-interface-evolution.png" width="2007" height="933" alt="PINO and local FD101 roughness histories for 64 interfaces, with mean surface recession across five seconds"></a>
  <figcaption><strong>Companion figure.</strong> Each row follows one test interface at 21 times over 5 s, ordered from the smoothest initial FD101 profile at the bottom to the roughest at the top. Both heatmaps show RMS interface roughness across the 100 µm width. The median falls from 4.17 to 1.00 µm for PINO and from 4.17 to 1.02 µm for FD101. The right panel shows the drop in mean height from each profile's own initial height. At 5 s its median is 7.19 µm for PINO and 7.26 µm for FD101. Shading gives the 10th–90th percentiles across FD101 profiles. Each measurement integrates the profile joining the 101 interpolated φ = 0.5 crossings. <a href="assets/case-coverage/electropolish2d-interface-evolution.pdf">Editable PDF</a> · <a href="assets/case-coverage/electropolish2d-interface-evolution.csv">64 paired histories (CSV)</a> · <a href="assets/case-coverage/electropolish2d-interface-evolution.json">Field sources and units</a>.</figcaption>
</figure>

<p><a href="assets/spatial-method-phase-errors/phase-error-violins.pdf">Phase-error distributions across cases (violin plot, PDF)</a> · <a href="assets/case-coverage/electropolish2d-phase-errors.csv">Phase errors for all 64 test samples by ID (CSV)</a> · <a href="assets/case-coverage/electropolish2d-phase-errors.pdf">Per-sample error figure (PDF)</a>.</p>

## References and comparisons

The featured 15,000-step Nonlocal PINO averages **1.2141% pooled and 1.0168%
terminal phase error**. Evaluation uses an independent centered local FD101
reference with mirrored side-wall closure, 64 unseen interfaces,
\(101\times51\) nodes and 21 saved times.
[Per-interface errors](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_best_nonlocal_table_main.json).

The seed-42 rolling-pool 10k checkpoint scored 1.547% pooled and 1.326%
terminal phase error, and 1.860% pooled and 1.580% terminal concentration
error. It scored 1.637% pooled phase error on the four finer FD401 cases.
It had the lower final error of the two rolling-pool seeds below.

The current spatial study compares fixed and rolling pools with identical cold model and Adam state, initial profiles, times, IC/BC queries and safe padding. Both use width 96, 16 shared times and 10,000 updates.

| Runtime seed | Pool | Phase pooled / terminal | Concentration pooled / terminal | Warm step median |
| --- | --- | ---: | ---: | ---: |
| 42 | Fixed | 1.747% / 1.526% | 2.089% / 1.827% | 40.06 ms |
| 42 | Rolling | **1.547% / 1.326%** | **1.860% / 1.580%** | 41.61 ms |
| 43 | Fixed | 2.633% / 2.050% | 3.142% / 2.440% | 39.78 ms |
| 43 | Rolling | **2.465% / 1.672%** | **2.930% / 2.001%** | 41.93 ms |

All four arms ran serially on the same RTX 4090. Warm steps include synchronized condition preparation, spatial transfer and updates after the first 100 steps. Active peak memory is about 13.0 GiB. Rolling improves errors in both pairs with about 4–5% more step time. Seed-to-seed spread is larger than the pooled improvement within each pair.

The historical 5,000-step local-AD comparison used the same FD101 bank. Its two arms share the initial model and actual condition, time, core, IC and prescribed-boundary draws. The AD arm computes coordinate Hessian traces and adds the side-wall loss.

| Quantity | Nonlocal PINO, 5,000 steps | Local-AD PINO, 5,000 steps |
| --- | ---: | ---: |
| Phase \(L^2\), pooled / terminal | 4.427% / 3.176% | 8.595% / 5.498% |
| Concentration \(L^2\), pooled / terminal | 5.222% / 3.779% | 9.835% / 6.431% |
| Cold training process | 368.35 s | 693.03 s |
| First update, compilation plus call | 223.35 s | 533.87 s |
| Warm synchronized update mean | 16.71 ms | 19.35 ms |

The reported cold time includes setup and periodic evaluation. It excludes reference generation and the final 64-input test. On the direct nonlocal target, the historical 5,000-step graph model gives 4.392% pooled and 3.041% terminal phase error. The paired experiment measures this geometry family and one initialization.

## Three-method comparison

The cold 10k control compares **Nonlocal, Local AD and FEM PINO** with width 96,
batch 8 fresh initial profiles, 16 random shared times, Adam and the same rolling 256-core stream. Initial
model/Adam state, actual profile/time/core draws and saved common-input witnesses
pass exact matching. The comparison-only prescribed encoder/IC/Dirichlet data
use the existing SDF on CPU in FP64 with one FP32 cast; model training stays FP32.
Production defaults are unchanged.

FEM PINO uses the assembled P1 lumped weak operator \(M_L^{-1}K\) on the rectangular
mesh, with natural homogeneous side-wall Neumann flux and complete sampled rows.
It is a trained neural operator. The common **numerical reference** is an
independent local finite-difference solver. Nonlocal and FEM retain two L1 PDE
and three MSE IC/Dirichlet groups; Local AD adds a positive-time side-wall
Neumann penalty. The original random initial slopes are retained.

| Method | Phase | Concentration | Channel mean |
|---|---:|---:|---:|
| Nonlocal | 1.9713% | 2.3563% | 2.1638% |
| Local AD | 4.3904% | 5.1374% | 4.7639% |
| FEM PINO | 1.8486% | 2.2072% | 2.0279% |

<figure>
  <a href="assets/electropolish2d_three_method_convergence.png"><img src="assets/electropolish2d_three_method_convergence.png" width="2007" height="708" alt="Phase and concentration convergence on all 64 test cases for three PINO methods"></a>
  <figcaption>All 41 evaluations at steps 0, 250, …, 10,000 use the same 64 local-FD cases. Thin solid lines show raw sample means; thicker lines show log-LOWESS with span 0.22. Shading is a pointwise 95% empirical bootstrap interval from 2,000 resamples of complete case trajectories, paired across methods (seed 20261114). These are conditional intervals for a reused cohort and one training realization, not cross-seed uncertainty or guaranteed population/simultaneous coverage; smoothing and model-selection bias are not covered. The 401-point display grid adds no observations. <a href="assets/electropolish2d_three_method_convergence.pdf">Editable PDF</a>.</figcaption>
</figure>

<figure>
  <a href="assets/electropolish2d_three_method_distribution.png"><img src="assets/electropolish2d_three_method_distribution.png" width="2007" height="708" alt="Final 10k phase and concentration error violins on 64 common local-FD test cases"></a>
  <figcaption>Final 10k weights, 64 errors per physical channel. Each error is the equal-node space-time norm on the 101×51 local-FD grid and 21 uniform saved times from 0 to 1, normalized per sample/channel before averaging samples. Extra early snapshots are excluded from this statistic. Log-error Gaussian KDE uses Scott bandwidth, three-bandwidth tails and internal quartiles; tails are density estimates, not extra samples. Axes show raw ratios without percentage scaling. <a href="assets/electropolish2d_three_method_distribution.pdf">Editable PDF</a>.</figcaption>
</figure>

FEM PINO is slightly more accurate than Nonlocal in this matched run, while
both have lower errors than Local AD. One initialization and a repeatedly
inspected test cohort do not establish a stable cross-seed ranking. These
comparison weights do not replace the selected SOTA/default or main field image.

| Method | Cold training process | First compile + update | Warm update mean | Active peak |
|---|---:|---:|---:|---:|
| Nonlocal | 15.63 min | 169.02 s | 32.78 ms | 12.03 GiB |
| Local AD | 18.27 min | 399.30 s | 23.32 ms | 5.41 GiB |
| FEM PINO | 15.44 min | 166.71 s | 32.32 ms | 12.02 GiB |

All three arms ran serially on the same RTX PRO 6000 Blackwell Server Edition
(UUID `GPU-85fe6412-636e-5d3c-d5f0-d1e9523c3faa`). Cold process time includes setup,
compilation, all in-training evaluation and input preparation; it excludes
reference generation and the separate final 64-case inference. Warm update time
includes synchronized differentiated loss/optimizer work, excluding condition
preparation, spatial transfer and evaluation. Mean condition preparation after
the first call is 33.22 / 35.98 / 32.99 ms (NL/AD/FEM), including the common CPU SDF
path; it is not isolated incremental host overhead. AD retains the shared graph
preparation for matching draws, so this is not an optimized graph-free pipeline.
AD uses less active memory and has faster warm updates here, but its longer
initial compilation increases total cold cost. Active peaks are JAX allocator
peaks, not the approximately 76 GiB preallocated pool. No universal speed claim follows.

[Exact checkpoint/configuration/figure record](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_three_method_figures.json)
· [resource measurements](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/electro_three_method_resources.json)
· [reproduction guide](https://github.com/NanxiiChen/nonlocal-pino/blob/main/docs/PINO_COMPARISON_FIGURES.md).
The earlier attempt with roundoff-sized input mismatches remains recorded;
the figures above use only the corrected fully paired run.

## Nonlocal horizon and grid spacing

We varied the training grid spacing \(h\) and the ratio \(r=\delta/h\)
of the nonlocal horizon to that spacing. Each of the 18 runs used seed 42,
10,000 Adam updates and 256 core nodes per update. The interface thickness,
kernel normalization and network architecture stayed fixed.

We evaluated each final model on the same 64 held-out interfaces at all
5,151 nodes of the local finite-difference grid and 21 equally spaced times.
For each interface we computed the space–time relative \(L^2\) error
separately for phase and concentration, then averaged the two errors.
[Table 1](index.html#table-1) reports phase error alone for the featured model.

<figure class="wide-figure">
  <a href="assets/electropolish-horizon/case_ii_sensitivity.pdf"><img src="assets/electropolish-horizon/case_ii_sensitivity.png" width="1950" height="602" alt="The lowest mean error occurs at a horizon ratio of 2 on the coarsest and finest grids and 2.5 on the intermediate grid. At fixed horizon 0.015 the error distributions shift downward with refinement." loading="lazy"></a>
  <figcaption>Panel (a) shows all 18 means. Panel (b) compares the six ratios at <var>h</var> = 1/200. Panel (c) holds <var>δ</var> = 0.015 fixed, with ratios of 1.5, 2.25 and 3 from left to right. Color encodes the mean on one linear scale (0.01 = 1%). Each violin shows 64 profile errors on a log scale. Dashed lines mark the 25th, 50th and 75th percentiles. <a href="assets/electropolish-horizon/case_ii_sensitivity.pdf">Editable PDF</a> · <a href="assets/electropolish-horizon/sensitivity.csv">All 18 settings (CSV)</a> · <a href="assets/electropolish-horizon/scores.csv">Per-profile errors (CSV)</a>.</figcaption>
</figure>

**Fixed spacing.** On the finest grid, \(r=2\) gave the lowest mean
error (**1.728%**) and the lowest error on 54 of 64 profiles. The
lowest mean occurred at \(r=2\) on the coarsest grid and \(r=2.5\)
on the intermediate grid.

**Fixed ratio.** Halving \(h\) from \(1/100\) to \(1/200\) also halved
\(\delta\). At \(r=1.75\), the mean rose from 2.351% to 2.907% and
55 profiles had higher errors. At \(r=2.25\), the mean fell from
3.637% to 2.723% and 63 profiles had lower errors.

**Fixed horizon.** At \(\delta=0.015\), the mean fell from 4.398% to
3.355% to 2.476% as \(h\) decreased from \(1/100\) to \(1/150\) to
\(1/200\). All 64 profiles improved between the endpoints and 51
improved at both steps. These single-seed results measure prediction
accuracy at a fixed training budget. They do not establish a convergence
rate for the spatial discretization.
[Study protocol and reproduction](https://github.com/NanxiiChen/nonlocal-pino/blob/main/docs/tasks/archive/horizon-complete.md).

## Time-feature fusion comparison

Both architectures use optimized time JVP. Time derivatives are computed at
the PDE core points, with field values retained on the full spatial stencil.
FiLM reuses spatial cross-attention to the initial-interface patch tokens across sampled times and
modulates each decoder layer. The joint model adds time to the attention query
and repeats cross-attention for every sampled time. Both runs use Adam and the same five loss terms.

Both runs start cold on the same RTX PRO 5000 72 GB with seed 42, matched
training draws, and 15,000 updates. All 61 evaluations use
the same 64 local finite-difference test cases. The metric computes an equal-point
space-time relative L² norm per physical channel and sample, then averages
over phase, concentration and samples. The table uses the final checkpoint.

| Temporal architecture | Phase | Concentration | Channel mean | Complete cold wall time |
|---|---:|---:|---:|---:|
| Decoder FiLM | 1.5378% | 1.8461% | 1.6919% | 1239.902 s |
| Joint space-time query | 1.4322% | 1.7262% | 1.5792% | 2051.952 s |

<figure>
  <a href="assets/electropolish2d_optimized_time_fusion_convergence.pdf"><img src="assets/electropolish2d_optimized_time_fusion_convergence.png" width="1003" height="708" alt="Optimized JVP convergence for FiLM and joint space-time queries" loading="lazy"></a>
</figure>

Thin lines show the measured means and thick lines show log-LOWESS trends.
Shading gives the pointwise 95% bootstrap interval over the 64 case
trajectories for this training seed. Wall time includes startup, compilation,
training, in-training evaluation, final saves and process exit.
[Editable PDF](assets/electropolish2d_optimized_time_fusion_convergence.pdf) · [Combined convergence figure with Ceramic Corrosion](index.html#film-vs-joint-convergence) · [Checkpoints, metrics and reproduction record](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_core_jvp_fusion_figures.json).

## Fixed initial-condition library size

Five cold 15k runs use nested fixed libraries of 32/64/128/256/512 initial profiles.
The continuous-online control also trains for 15k. All six share initialization,
physics, width 96/batch 8, 16 random times, Adam, rolling 256-core/halo sampling,
the original learning-rate schedule and 64 local-FD test cases. Only the number
of distinct training profiles changes; fixed libraries contain input coefficients,
not evolved reference fields. Online sampling draws fresh profiles each update.

For each test input and each physical channel (phase and concentration), compute
the equal-point relative L2 norm over the full 101×51 grid and 21 uniform times.
Average the two channel errors within each input, then average 64 inputs.
The table uses final 15k weights and reports one sample standard deviation
across the 64 inputs.

| Training profiles | Phase | Concentration | Channel mean ± sample SD |
|---|---:|---:|---:|
| 32 | 15.6599% | 17.2311% | 16.4455% ± 3.6397% |
| 64 | 11.5526% | 12.9896% | 12.2711% ± 3.1282% |
| 128 | 5.0167% | 5.8947% | 5.4557% ± 2.2159% |
| 256 | 1.9316% | 2.3116% | 2.1216% ± 0.9882% |
| 512 | 1.8466% | 2.1998% | 2.0232% ± 0.7165% |
| Continuous online | 1.3960% | 1.6711% | 1.5335% ± 0.5809% |

<figure class="wide-figure">
  <a href="assets/electro_ice_budget.pdf"><img src="assets/electro_ice_budget.png" width="2007" height="708" alt="Electropolishing mean error decreases at every tested size from 32 to 512 profiles. Online sampling gives a mean of 1.5335%." loading="lazy"></a>
  <figcaption>Blue points show the lowest mean error among fixed libraries up to each size. In panel (a) each larger library improved on the previous one, so every point matches its table row. Red dashed lines show online sampling. In <a href="ice-melting.html#training-library-size">Ice melting</a>, the best fixed mean came from 128 ellipsoids. <a href="assets/electro_ice_budget.pdf">Editable PDF</a> · <a href="assets/electro_ice_library_scores.csv">Per-input scores (CSV)</a> · <a href="assets/electropolish2d_library_size_error.pdf">Electropolishing with sample SD</a>.</figcaption>
</figure>

Online sampling has the lowest final mean in this run. Increasing the fixed
library from 256 to 512 gives a smaller improvement than the earlier increases.

This is one initialization and one nested input library. Larger fixed libraries
and online sampling do not guarantee a monotonic accuracy improvement at a finite
budget. The earlier 10k Electropolish study used a different GPU and runtime.
Panel (a) uses only the 15k Electropolish endpoints. The shared prescribed-input
path evaluates encoder/IC/Dirichlet data in CPU FP64 then casts once to FP32;
network training remains FP32. Defaults remain continuous online profiles.

The opt-in `operator.condition_library` explicitly specifies `path`, `count` and
`sampling='uniform_with_replacement'`. All final fields, coefficient banks,
weights and configs remain at the direct paths in the provenance record.

[Final 15k statistics, direct inputs and reproduction](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/electropolish_library15k_results.json) · [Historical 10k study](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/fixed_condition_library_results.json).

## Time-derivative comparison

Six networks trained from matched initial weights for 15,000 updates each. The
spatial residual and the stream of random initial interfaces were held fixed.
One run differentiated time with JVP. The other five used backward differences
on uniform time grids with backward Euler on the first interval and BDF2 after
that. Each update sampled 16 times. At the final checkpoint, each phase and
concentration error pools 21 times and 5,151 nodes against local finite
differences. The channel mean averages both fields across the same 64 interfaces.

| Time derivative | Phase | Concentration | Channel mean | Cold time |
|---|---:|---:|---:|---:|
| Continuous JVP | 1.3222% | 1.5806% | 1.4514% | 3013.8 s |
| BDF2, 25 intervals | 1.4530% | 1.7385% | 1.5957% | 3671.1 s |
| BDF2, 50 intervals | 1.4788% | 1.7697% | 1.6242% | 3510.4 s |
| BDF2, 100 intervals | 1.3325% | 1.5918% | 1.4622% | 3528.4 s |
| BDF2, 150 intervals | 1.4779% | 1.7579% | 1.6179% | 3498.9 s |
| BDF2, 200 intervals | 1.6892% | 2.0292% | 1.8592% | 3591.1 s |

JVP had the lowest channel mean in this paired seed. BDF2 with 100 intervals came closest, at 1.4622% versus 1.4514%. Cold times include setup, compilation, training, evaluation and final writes on the same RTX 4080 SUPER.

<figure>
  <a href="assets/electropolish2d_time_derivatives.png"><img src="assets/electropolish2d_time_derivatives.png" width="2007" height="755" alt="Final error across 64 cases and cold training time for JVP and five BDF2 time grids"></a>
  <figcaption>Shading gives one sample standard deviation across initial interfaces. The JVP baseline samples continuous time. <a href="assets/electropolish2d_time_derivatives.pdf">Editable PDF</a> · <a href="https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/electropolish_time_derivative_results.json">Per-case errors and timing records</a>.</figcaption>
</figure>

## Implementation and reproduction

| Component | Selected setting |
| --- | --- |
| Condition | \(32\times64\) image, \(4\times8\) patches, 64 tokens |
| Model | Width 96, four heads, two encoder blocks, spatial cross-attention and three time-FiLM layers |
| Spatial work | \(101\times51\) graph, horizon 0.02, 256 cores plus full halo, 32 initial sets and a background rolling FIFO |
| Samples per update | 8 fresh initial profiles and 16 shared times |
| Background pool | One CPU worker, 32 prefetched sets, fixed 3,328-node / 3,072-edge capacities |
| Optimizer | Adam, \(10^{-3}\) initial rate, 10,000 updates, ordinary FP32 |

~~~bash
source .venv/bin/activate
python -m examples.electropolish2d.train \
  --config=examples/electropolish2d/configs/train_operator.py
~~~

The preset expects its prepared monitoring bank. The independent native/local evaluation banks and local-AD control are documented in the [example and reference preparation guide](https://github.com/NanxiiChen/nonlocal-pino/blob/main/examples/electropolish2d/README.md).
