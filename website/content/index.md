Five phase-field case studies show how to learn an evolution operator from governing equations, prescribed data and geometry. The report covers the network, the spatial discretization and the evidence behind each selected result.

## Operator learning from physics

A condition \(a\) specifies an initial field on a fixed domain or specifies the domain and its known inputs. The network is trained over a family of conditions and returns a trajectory sampled at query coordinates.

$$
\mathcal G_\theta(a)(\mathbf x,t)
  \longmapsto \bigl(\phi_\theta(\mathbf x,t),\,\ldots\bigr),
  \qquad \mathbf x\in\Omega_a .
$$

The auxiliary fields depend on the PDE. Training evaluates physical residuals at sampled times and points, alongside any soft initial or boundary constraints. Positive-time solver trajectories enter evaluation only. A single trained operator handles multiple inputs from its condition family.

<figure class="architecture-figure">
  <a href="assets/architecture.svg"><img src="assets/architecture.png" width="2125" height="621" alt="Spatial layers update a coordinate state using patch tokens or the mean of boundary and bulk attention outputs. The final state and time determine the field. A time JVP and a nonlocal stencil supply its PDE derivatives."></a>
  <figcaption>A regular grid uses one patch-attention update. On a point cloud, each layer reads the boundary and bulk with a shared query and averages their outputs. <a href="architecture.html#layer-counts-by-case">Layer counts by case</a> · <a href="assets/architecture.pdf">Paper figure (PDF)</a> · <a href="assets/architecture.svg">Zoomable SVG</a>.</figcaption>
</figure>

## Method chapters

| Chapter | Contents |
| --- | --- |
| [Conditional architecture](architecture.html) | 2D/3D patch encoding, weighted point streams, cross-attention and shared spatial features |
| [Nonlocal spatial calculus](spatial-calculus.html) | Interior Taylor moments, weighted graph assembly, [bond visibility and tracer transport around an open or sealed baffle](spatial-calculus.html#diffusion-around-an-insulating-baffle), and moment-corrected channel stencils |
| [Training and validation](training.html) | Sampling and rolling pools, hard lifts, inverse-gradient balancing, residual preconditioning and evaluation protocols |

The spatial operator evaluates derivatives from neighboring predictions, avoiding repeated coordinate Hessians for Laplacians in the loss. Time differentiation still uses a JVP. Parameter gradients remain part of training, and the channel still uses an AD curl to recover velocity from its streamfunction.

## Case studies

<span id="table-1"></span>

**Table 1.** Mean phase relative \(L^2\) errors on 64 inputs per benchmark.

| Case | Varying condition | Model | Phase relative \(L^2\), pooled / terminal | Reference and cohort |
| --- | --- | --- | ---: | --- |
| [01 · Ice melting](ice-melting.html) | Initial ellipsoid | Driven Allen–Cahn | 0.1066% / 0.1778% | Independent local FD, 64 held-out ellipsoids |
| [02 · Electropolish](electropolish.html) | Initial rough interface | KKS AC/CH | 1.2141% / 1.0168% | Local finite differences, 64 unseen interfaces |
| [03 · Spinodal decomposition](spinodal.html#independent-fem-generalization) | Two hole positions and radii | Confined Cahn–Hilliard | **4.6871% / 4.7824%** | Independent local FEM on 64 unseen geometries, 44 of 64 below 5% |
| [04 · Two-phase flow](two-phase-flow.html) | Upper and lower channel walls | Incompressible NS–CH | 1.6717% / 1.9463% | Independent local mixed FEM, 64 held-out channels, natural scalar no-flux |
| [05 · Ceramic-particle corrosion](particle-corrosion.html) | Six inert particle shapes and poses | KKS AC/CH | 3.3608% / 6.2477% | Independent local P1 FEM, 64 held-out geometries |

Each row averages per-input phase errors over 64 inputs held out from training. Pooled errors use the full saved trajectory, and terminal errors use its final frame. For each case, the featured checkpoint has the lowest observed mean pooled error among the verified Nonlocal PINO checkpoints on that benchmark. The main galleries and both error distributions use these weights. [Table 1 data (CSV)](assets/spatial-method-phase-errors/table1-phase-benchmarks.csv) · [Checkpoints and results](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_best_nonlocal_table_main.json).

## Field evolution across geometries

Each main figure follows **three of 64 test samples** at five times. The rows rank 1st, 32nd and 64th by full-trajectory phase error. The panel labels give the phase error at the displayed time. Each companion gallery shows 24 samples at one time. The Ice melting and Electropolish histories and pooled error plots cover all 64 test samples.

| Case | Selection for each gallery | Download PDFs |
| --- | --- | --- |
| [Ice melting](ice-melting.html#field-evolution) | Central slices at 5 s, evenly spaced by test ID | [Slices](assets/case-coverage/icemelting3d-terminal24.pdf) · [Solid fraction](assets/case-coverage/icemelting3d-solid-fraction.pdf) · [Errors](assets/case-coverage/icemelting3d-phase-errors.pdf) |
| [Electropolish](electropolish.html#field-evolution) | Profiles at 5 s, evenly spaced by test ID | [Fields](assets/case-coverage/electropolish2d-terminal24.pdf) · [Roughness and recession](assets/case-coverage/electropolish2d-interface-evolution.pdf) · [Errors](assets/case-coverage/electropolish2d-phase-errors.pdf) |
| [Spinodal](spinodal.html#independent-fem-generalization) | Geometries at time 3, evenly spaced by draw ID | [Fields](assets/case-coverage/spinodal-terminal24.pdf) · [Signed errors for 3 ranked cases](assets/confined_ch2d_online_fields.pdf) |
| [Two-phase flow](two-phase-flow.html#field-evolution) | First 24 channels at time 4 | [Mid-passage fields](assets/channel-natural64/channel-natural-midpass24.pdf) |
| [Ceramic corrosion](particle-corrosion.html#field-evolution) | Random draw without replacement at 350 s | [Fields and FEM fronts](assets/case-coverage/ceramic_fronts24.pdf) |

<figure>
  <a href="assets/spatial-method-phase-errors/phase-error-violins.pdf"><img src="assets/spatial-method-phase-errors/phase-error-violins.png" width="1594" height="803" alt="Space–time phase error distributions for the selected Nonlocal PINO checkpoints on the 64 test inputs of each case."></a>
  <figcaption>Space–time phase error over 64 test inputs per case. The checkpoints give the lowest observed mean phase error among verified Nonlocal models on the same local benchmarks. The <a href="#additional-spatial-method-comparison">three-method figure</a> uses these same checkpoints and scores. Solid lines mark medians and dashed lines mark quartiles. The axis and violin density estimates use a log scale (0.01 = 1%). Ice melting and Electropolish use local FD. The other cases use local FEM. <a href="assets/spatial-method-phase-errors/phase-error-violins.pdf">Editable PDF</a> · <a href="assets/spatial-method-phase-errors/phase-error-violins.csv">All 320 input errors</a>.</figcaption>
</figure>

The online Spinodal model trained for 5 h 58 min with 20,000 coarse-graph updates
and 14,000 fine-graph updates. On 64 geometries held out from training and model
selection, the mean space-time phase error against FEM was 4.6871% (95% bootstrap
interval 4.1927–5.2217%). Twenty geometries exceeded 5%, with a worst case of
11.9636%. [FEM fields and errors across all 64 geometries](spinodal.html#independent-fem-generalization). The same frozen PINO averaged 4.5525% against direct integration of its calibrated graph. The direct graph solution averaged 1.8182% against FEM. [Matched 64-case comparison](spinodal.html#how-closely-does-the-frozen-pino-reproduce-its-graph-solver).

## Training with fixed and rolling inputs

Online sampling drew fresh inputs at every update. It gave the lowest
final mean error in both studies. For [Electropolish](electropolish.html#fixed-initial-condition-library-size),
the mean was **1.5335%** online and **2.0232%** with 512 fixed profiles.
For [Ice melting](ice-melting.html#training-library-size), it was **0.0995%**
online and **0.1337%** with 128 fixed ellipsoids.

<figure class="wide-figure">
  <a href="assets/electro_ice_budget.pdf"><img src="assets/electro_ice_budget.png" width="2007" height="708" alt="The lowest fixed-library mean improves through 512 profiles for Electropolishing and through 128 ellipsoids for Ice melting. Online sampling gives a lower mean in both cases." loading="lazy"></a>
  <figcaption>Each blue point shows the lowest mean error among all tested fixed libraries up to that size. The last three points in panel (b) all use the 128-ellipsoid result. Red dashed lines show online sampling. Each final model was evaluated on 64 local finite-difference tests. Panel (a) averages phase and concentration errors. Panel (b) measures phase error. <a href="assets/electro_ice_budget.pdf">Editable PDF</a> · <a href="assets/electro_ice_library_scores.csv">Per-input scores at every size (CSV)</a>.</figcaption>
</figure>

For Ceramic corrosion, four fixed geometry libraries of 32, 64, 128 and 256
geometries gave mean errors of 4.5620%, 4.1456%, 3.8523% and 3.7175% on
64 FEM cases after 20,000 updates. Two rolling runs gave 3.9539% and 4.0182%.
[Ceramic library results](particle-corrosion.html#fixed-geometry-library-and-training-stability).

## Reading the evidence

- **Direct nonlocal integration** tests how accurately the network reproduces the specified spatial discretization.
- **An independent local solver** also exposes the discrepancy between spatial models and their discretizations. Some cases report both targets on matched inputs.
- **A training control** isolates only the changes documented in that experiment. The electropolish study reports a matched local-AD control, and other cases report optimizer, architecture or sampling comparisons.


## Additional spatial-method comparison

<figure class="wide-figure">
  <a href="assets/spatial-method-phase-errors/pino_spatial_phase_error_distributions.pdf"><img src="assets/spatial-method-phase-errors/pino_spatial_phase_error_distributions.png" width="2007" height="507" alt="Five panels compare the phase-field error distributions of Nonlocal PINO, AD PINO and FEM weak-form PINO. The middle AD position in Spinodal is empty."></a>
  <figcaption>Space–time relative L² error for the phase field <var>φ</var>. Each violin summarizes 64 errors against a shared local reference within its case. The Nonlocal checkpoints match the overview figure, and the AD and FEM weak-form checkpoints come from the original controls. The checkpoint choices can differ in training configuration and update count. Each panel uses an independent logarithmic axis, and dashed lines mark the sample quartiles. FEM weak-form PINO uses finite-element weak spatial operators and boundary terms in its training residual. Spinodal compares Nonlocal at 34k with FEM weak-form PINO at 35k. The AD slot remains empty because the training budget was infeasible within the allocated runtime. <a href="assets/spatial-method-phase-errors/pino_spatial_phase_error_distributions.pdf">Editable PDF</a> · <a href="assets/spatial-method-phase-errors/pino_spatial_phase_error_distributions.csv">Per-input phase errors (CSV)</a>.</figcaption>
</figure>

The [two-phase channel comparison](two-phase-flow.html#three-method-comparison)
pairs all three frozen models with independent FEM trajectories on the same
64 held-out channel geometries. At 20,000 updates, mean phase errors are **1.67% / 2.16% / 4.78%** (natural-flux Nonlocal / Local AD / FEM PINO), and velocity errors are 1.83% / 2.15% / 4.52%.
The featured nonlocal graph handles scalar no-flux at the walls and outlet. An explicit-Neumann control gives similar phase accuracy and smaller mean velocity and pressure errors on the same channels. [Matched boundary comparison](two-phase-flow.html#scalar-boundary-comparison) · [Paired scores for all three methods](assets/channel-natural64/channel-natural-distribution64.csv).

The [original Electropolish three-method control](electropolish.html#three-method-comparison)
uses 10k steps and the same 64 local-FD test inputs at all 41 evaluations.
Nonlocal / Local AD / FEM PINO phase errors are 1.9713% / 4.3904% / 1.8486%; concentration
errors are 2.3563% / 5.1374% / 2.2072%. FEM and Nonlocal are close in this one run.
AD has faster warm updates and lower active memory, but longer compilation;
complete cold times are 15.63 / 18.27 / 15.44 minutes. The chapter separates these
costs and retains the selected SOTA model independently of the comparison.

The [original Melting three-method control](ice-melting.html#three-method-comparison)
uses final 10k weights on 64 test ellipsoids. Against the local finite-difference
reference, mean phase errors are 0.1767% / 0.1302% / 0.0911% for Nonlocal,
AD and FEM weak-form PINO, respectively. Each error uses 24³ volume queries
at five times. Cold training times are 6.89 / 10.37 / 7.35 minutes.

See [complete cold training costs](training.html#cold-training-wall-clock-cost)
for process-wide timing, including initialization, compilation, in-training
evaluation and final writes. Warm-update costs are reported separately;
historical GPU and timing-resolution differences remain explicit.

## Nonlocal horizon and grid spacing

In [Electropolish](electropolish.html#nonlocal-horizon-and-grid-spacing),
refining the training grid at a fixed horizon \(\delta=0.015\) reduced
the mean error from **4.398%** to **3.355%** to **2.476%**.
All 64 test profiles improved from the coarsest to the finest grid.
Holding the ratio \(\delta/h\) fixed gave a different pattern.
Halving the grid spacing \(h\) raised the mean error at a ratio of
1.75 and lowered it at 2.25.

<figure class="wide-figure">
  <a href="assets/electropolish-horizon/case_ii_sensitivity.pdf"><img src="assets/electropolish-horizon/case_ii_sensitivity.png" width="1950" height="602" alt="Mean errors for three grid spacings and six horizon ratios, with error distributions at fixed spacing and fixed horizon. The lowest mean is 1.728% at h = 1/200 and δ/h = 2." loading="lazy"></a>
  <figcaption>Each score averages the space–time relative L² errors of phase and concentration against local finite differences after 10,000 updates. Color shows the mean over 64 profiles on a common scale (0.01 = 1%). Violins show the individual errors on a log scale. Dashed lines mark the quartiles. <a href="assets/electropolish-horizon/case_ii_sensitivity.pdf">Editable PDF</a> · <a href="assets/electropolish-horizon/sensitivity.csv">All 18 settings (CSV)</a> · <a href="assets/electropolish-horizon/scores.csv">Per-profile errors (CSV)</a>.</figcaption>
</figure>

## Temporal feature controls

The [Electropolish temporal comparison](electropolish.html#time-feature-fusion-comparison) uses optimized time JVP. FiLM and joint query give **1.692% / 1.579%** mean error and **20.67 / 34.20 min** of complete cold wall time.

The [Ceramic temporal comparison](particle-corrosion.html#time-film-versus-joint-query) uses optimized time JVP. FiLM and joint query give **4.083% / 3.978%** mean error and **47.60 / 170.14 min** of complete cold wall time. Both Ceramic runs use adaptive causal weighting.

<figure id="film-vs-joint-convergence" class="wide-figure">
  <a href="assets/film_joint_query_convergence.pdf"><img src="assets/film_joint_query_convergence.png" width="2007" height="649" alt="Relative L² error versus wall time for Temporal FiLM and Joint (x, t) in two panels, Electropolish and Ceramic Corrosion."></a>
  <figcaption>Convergence with optimized time JVP. Error averages the space–time relative L² norms for phase and concentration over 64 test cases per panel. Thin lines give the observed means, thicker lines show log-LOWESS trends, and shading gives the pointwise 95% bootstrap intervals over test trajectories. The final marker uses the complete cold process time. <a href="assets/film_joint_query_convergence.pdf">Editable PDF</a>.</figcaption>
</figure>

The separate [Melting temporal control](ice-melting.html#time-feature-fusion-comparison) reports 10k FiLM and joint-query mean phase errors of 0.1767% and 0.1391% on the 64 local FD references. The complete cold wall times are 6.89 and 14.99 min.

## Time derivatives

Continuous-time JVP gave the lowest mean error in both studies for seed 42.
For [ice melting](ice-melting.html#full-grid-training-time), it was also the
fastest run at 6.15 min. For [ceramic corrosion](particle-corrosion.html#full-grid-training-time),
the two coarsest BDF2 grids finished sooner, but their mean errors exceeded
32% compared with 3.92% for JVP.

<figure id="full-grid-training-time" class="wide-figure">
  <a href="assets/melting_ceramic_full_grid_time_log.pdf"><img src="assets/melting_ceramic_full_grid_time_log.png" width="2007" height="744" alt="JVP has the lowest mean error in both studies. It is fastest for ice melting. For ceramic corrosion, BDF2-16 and BDF2-32 finish sooner but have much larger errors." loading="lazy"></a>
  <figcaption>Each violin shows the space-time relative L² errors of 64 held-out cases at the run’s wall time. Both axes are logarithmic. Dashed lines mark the quartiles. An error of 0.05 means 5%. The left panel shows phase error against local FD. The right panel averages phase and concentration errors against local FEM. <a href="assets/melting_ceramic_full_grid_time_log.pdf">Editable PDF</a> · <a href="assets/melting-full-grid-time-figure.json">Ice melting data</a> · <a href="assets/ceramic-full-grid-time-figure.json">Ceramic corrosion data</a>.</figcaption>
</figure>

Each BDF2 update evaluated every positive endpoint of a grid with 16, 32,
64 or 128 intervals. JVP sampled continuous times. Wall time covers the
entire training process on one RTX 4090, including setup, compilation and
monitoring. The [Electropolish comparison](electropolish.html#time-derivative-comparison)
used a separate sampled-time protocol.
