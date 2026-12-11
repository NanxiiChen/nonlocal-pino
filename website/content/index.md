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

| Case | Varying condition | Model | Phase relative \(L^2\), pooled / terminal | Reference and cohort |
| --- | --- | --- | ---: | --- |
| [01 · Ice melting](ice-melting.html) | Initial ellipsoid | Driven Allen–Cahn | 0.2244% / 0.2837% | Independent local FD, 64 held-out ellipsoids |
| [02 · Electropolish](electropolish.html) | Initial rough interface | KKS AC/CH | 1.547% / 1.326% | Local finite differences, 64 unseen interfaces |
| [03 · Spinodal decomposition](spinodal.html#independent-fem-generalization) | Two hole positions and radii | Confined Cahn–Hilliard | **4.6871% / 4.7824%** | Independent local FEM on 64 unseen geometries, 44 of 64 below 5% |
| [04 · Two-phase flow](two-phase-flow.html) | Upper and lower channel walls | Incompressible NS–CH | 1.6717% / 1.9463% | Independent local mixed FEM, 64 held-out channels, natural scalar no-flux |
| [05 · Ceramic-particle corrosion](particle-corrosion.html) | Six inert particle shapes and poses | KKS AC/CH | 3.6965% / 6.5562% | Independent local P1 FEM, 64 held-out geometries, current default |

Each row averages the selected final checkpoint’s phase errors over 64 held-out inputs. Pooled errors cover the saved trajectory and terminal errors use its final frame. Evaluation points, time grids and reference solvers vary by case. [Melting and Ceramic per-case phase scores](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/overview_phase_cohorts64.json).

## Field evolution across geometries

Each main figure follows **three of 64 test samples** at five times. The rows rank 1st, 32nd and 64th by full-trajectory phase error. The table gives the sample count and selection for each companion figure.

| Case | Main figure and companion |
| --- | --- |
| [Ice melting](ice-melting.html#field-evolution) | Melting surfaces, solid volume fraction histories for 64 ellipsoids and 24 terminal slices |
| [Electropolish](electropolish.html#field-evolution) | Changing interface roughness and mean recession for 64 profiles |
| [Confined Spinodal](spinodal.html#independent-fem-generalization) | Phase separation and terminal phase fields at time 3 for 24 of 64 geometries, evenly spaced in draw-ID order |
| [Two-phase flow](two-phase-flow.html#field-evolution) | Droplet evolution and mid-passage fields at time 4 for the first 24 of 64 channels (Samples 01–24) |
| [Ceramic corrosion](particle-corrosion.html#field-evolution) | Front evolution around particles and PINO/FEM front overlays at 350 s for 24 of 64 geometries (six per particle-spacing group) |

<figure>
  <a href="assets/channel-natural64/phase-error-violins.pdf"><img src="assets/channel-natural64/phase-error-violins.png" width="1594" height="803" alt="Full-trajectory phase error distributions on 64 held-out samples in each of the five cases."></a>
  <figcaption>Each observation is one geometry evaluated over the complete trajectory with the field-gallery checkpoint. Solid lines mark medians and dashed lines mark quartiles. Each violin contains 64 samples. All 64 channel trajectories are paired with independent FEM solutions. The vertical axis is logarithmic (0.01 = 1%); the smooth violin tails are fitted in log-error space. Melting and Electropolish use local finite differences. The other three cases use local FEM. <a href="assets/channel-natural64/phase-error-violins.pdf">Editable PDF</a> · <a href="assets/channel-natural64/phase-error-violins.csv">All 320 geometry errors</a>.</figcaption>
</figure>

For Ceramic, the gallery and violin use the three-method comparison’s 20k Nonlocal PINO (mean phase error 3.8175%). The overview table uses the current 20k default (3.6965%) on the same 64 FEM geometries. [Ceramic checkpoints and evaluation](particle-corrosion.html#current-sota-default).

The online Spinodal model trained for 5 h 58 min with 20,000 coarse-graph updates
and 14,000 fine-graph updates. On 64 geometries held out from training and model
selection, the mean space-time phase error against FEM was 4.6871% (95% bootstrap
interval 4.1927–5.2217%). Twenty geometries exceeded 5%, with a worst case of
11.9636%. [FEM fields and errors across all 64 geometries](spinodal.html#independent-fem-generalization). The same frozen PINO averaged 4.5525% against direct integration of its calibrated graph. The direct graph solution averaged 1.8182% against FEM. [Matched 64-case comparison](spinodal.html#how-closely-does-the-frozen-pino-reproduce-its-graph-solver).

## Training with fixed and rolling inputs

On 64 local finite-difference tests, the 15,000-update Electropolish run with
fresh initial profiles averaged 1.5335% over phase and concentration. The
largest fixed library (512 profiles) gave 2.0232%.
[Electropolish library results](electropolish.html#fixed-initial-condition-library-size).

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
  <figcaption>Space–time relative L² error for the phase field <var>φ</var>. Each violin summarizes the 64 per-input errors against the same reference within its case. Each panel has its own logarithmic axis (0.01 = 1%), and dashed lines show the sample quartiles. Ice melting and Electropolish use local finite-difference references. Spinodal, Two-phase flow and Ceramic corrosion use independent FEM references. FEM weak-form PINO uses finite-element weak spatial operators and boundary terms in its training residual. The neural operator produces the predicted fields. Spinodal compares Nonlocal at 34k updates and FEM weak-form PINO at 35k. Its AD slot is empty because the training budget was infeasible within the allocated runtime. <a href="assets/spatial-method-phase-errors/pino_spatial_phase_error_distributions.pdf">Editable PDF</a> · <a href="assets/spatial-method-phase-errors/pino_spatial_phase_error_distributions.csv">Per-input phase errors (CSV)</a>.</figcaption>
</figure>

The [two-phase channel comparison](two-phase-flow.html#three-method-comparison)
pairs all three frozen models with independent FEM trajectories on the same
64 held-out channel geometries. At 20,000 updates, mean phase errors are **1.67% / 2.16% / 4.78%** (natural-flux Nonlocal / Local AD / FEM PINO), and velocity errors are 1.83% / 2.15% / 4.52%.
The featured nonlocal graph handles scalar no-flux at the walls and outlet. An explicit-Neumann control gives similar phase accuracy and smaller mean velocity and pressure errors on the same channels. [Matched boundary comparison](two-phase-flow.html#scalar-boundary-comparison) · [Paired scores for all three methods](assets/channel-natural64/channel-natural-distribution64.csv).

The [Electropolish three-method control](electropolish.html#three-method-comparison)
uses 10k steps and the same 64 local-FD test inputs at all 41 evaluations.
Nonlocal / Local AD / FEM PINO phase errors are 1.9713% / 4.3904% / 1.8486%; concentration
errors are 2.3563% / 5.1374% / 2.2072%. FEM and Nonlocal are close in this one run.
AD has faster warm updates and lower active memory, but longer compilation;
complete cold times are 15.63 / 18.27 / 15.44 minutes. The chapter separates these
costs and retains the selected SOTA model independently of the comparison.

The [Melting three-method comparison](ice-melting.html#three-method-comparison)
uses final 10k weights on 64 test ellipsoids. Against the local finite-difference
reference, mean phase errors are 0.1767% / 0.1302% / 0.0911% for Nonlocal,
AD and FEM weak-form PINO, respectively. Each error uses 24³ volume queries
at five times. Cold training times are 6.89 / 10.37 / 7.35 minutes.

See [complete cold training costs](training.html#cold-training-wall-clock-cost)
for process-wide timing, including initialization, compilation, in-training
evaluation and final writes. Warm-update costs are reported separately;
historical GPU and timing-resolution differences remain explicit.

## Temporal feature controls

The [Electropolish temporal comparison](electropolish.html#time-feature-fusion-comparison) uses optimized time JVP. FiLM and joint query give **1.692% / 1.579%** mean error and **20.67 / 34.20 min** of complete cold wall time.

The [Ceramic temporal comparison](particle-corrosion.html#time-film-versus-joint-query) uses optimized time JVP. FiLM and joint query give **4.083% / 3.978%** mean error and **47.60 / 170.14 min** of complete cold wall time. Both Ceramic runs use adaptive causal weighting.

The separate [Melting temporal control](ice-melting.html#time-feature-fusion-comparison) reports 10k FiLM and joint-query mean phase errors of 0.1767% and 0.1391% on the 64 local FD references. The complete cold wall times are 6.89 and 14.99 min.

## Time derivatives

On 64 local finite-difference profiles, continuous-time JVP gave 1.4514%
mean phase/concentration error in the 15k Electropolish study. On 64 native
nonlocal ellipsoids, JVP gave 0.1418% phase error in the 10k Melting study
and BDF2 with 200 intervals gave 0.0766%. Each chapter reports all six
settings, including coarse time grids, and the measured cold training cost.
[Electropolish](electropolish.html#time-derivative-comparison) ·
[Melting](ice-melting.html#time-derivative-comparison) ·
[Ceramic FEM comparison](particle-corrosion.html#time-derivative-accuracy).
