The operator learns spinodal decomposition in an elliptical vessel with two impermeable holes. Each domain receives the same ambient ten-mode initial texture restricted to its own material region.

## Setup and boundary data

The outer ellipse is centered at \((0.5,0.5)\) with semiaxes \((0.5,0.4)\). Hole centers are sampled from \([0.22,0.78]\times[0.27,0.73]\) and radii from \([0.045,0.12]\). Containment and a 0.025 clearance condition screen proposals. Walls are neutral and impermeable. The dimensionless horizon is \(T=3\).

<figure>
  <a href="assets/confined_ch2d-setup.png"><img src="assets/confined_ch2d-setup.png" width="1594" height="1435" alt="Fixed blue-orange initial fluctuations in an ellipse with two random holes and gray hatched walls"></a>
  <figcaption>Each geometry restricts the same initial function. Only the hole positions and radii vary. Colors show initial fluctuations; gray wall-band thickness is illustrative. <a href="assets/confined_ch2d-setup.pdf">Editable PDF</a>.</figcaption>
</figure>

## Governing equations and scaling

The Cahn–Hilliard chemical potential is the variational derivative of the double-well and gradient energy. With mobility \(M\), concentration-like phase \(\phi\) evolves by the divergence of its chemical-potential flux.

$$
\begin{aligned}
E[\phi]&=\int_\Omega
  \left[\tfrac{\beta}{4}(\phi^2-1)^2
        +\tfrac{\epsilon^2}{2}|\nabla\phi|^2\right]\,d\mathbf x,\\
\mu&=\beta(\phi^3-\phi)-\epsilon^2\Delta\phi,\qquad
\phi_t=M\Delta\mu,\qquad \partial_n\phi=\partial_n\mu=0 .
\end{aligned}
$$

The modeled parameters are dimensionless, with \(\beta=1\), \(M=0.02\), and \(\epsilon=0.06\). Natural neutral wetting gives the phase condition, and no chemical flux closes the mass balance.

## Nonlocal residual and loss

The current compact graph uses Cartesian cut-cell volumes and an explicit scalar lattice-moment calibration; the historical recipe uses triangle-cell areas. The symmetric graph excludes segments that cross the holes. With \(D_\delta\approx-\Delta\), eliminate the chemical potential before computing the phase residual.

$$
\mu_\delta=\beta(\phi^3-\phi)+\epsilon^2D_\delta\phi,\qquad
r=\phi_t+M D_\delta\mu_\delta .
$$

The output hard-imposes the initial phase and projects onto its per-geometry weighted mean \(m_0\). The exact initial field and mass need no additional loss. The closed graph also satisfies the weighted row identity described in [spatial calculus](spatial-calculus.html#regional-quadrature-and-walls).

The phase loss uses a frozen linear stable-part resolvent. Let \(V\) contain cell areas on its diagonal and \(S=V^{1/2}D_\delta V^{-1/2}\). Linearizing the phase equation about the known mean gives the modal rates \(q(\lambda)=M\lambda[\epsilon^2\lambda+\beta(3m_0^2-1)]\).

$$
P=V^{-1/2}\bigl[I+Tq(S)_+\bigr]^{-1}V^{1/2},
\qquad q(S)_+=U\,\mathrm{diag}\!\bigl(\max(q(\lambda_j),0)\bigr)U^\mathsf T.
$$

The loss evaluates \(Pr\). Growing modes retain unit gain, while stiff decaying modes are downweighted. The positive spectral weights preserve the zero set of the residual. The metric is built from the graph and known initial phase.

## Current online training

Online rolling geometry is the common workflow for subsequent experiments.
The current evaluated model starts with random weights and fresh SOAP and
keeps continuous-time JVP and a pure nonlocal PDE objective. The compact
graph uses visible quadratic pairs, cut-cell volumes and a scalar lattice
moment calibration. This empirically qualified sparse graph is not a proof
of a fully resolved finite-horizon continuum limit.

| Component | Current evaluated setting |
|---|---|
| Network | Width 384, four heads, four condition blocks, three time-FiLM layers |
| Geometry pool | 1024 slots, four CPU geometry workers, 32 replacements every 100 updates |
| Coarse stage | 20000 updates at \(\delta=0.032,h=0.024\) |
| Fine stage | 14000 updates at \(\delta=0.016,h=0.012\) |
| Sampling and optimizer | B16/Nt16, positive-time residuals, SOAP, initial lr 1e-3, FP32/highest |
| Constraints | Prescribed initial phase and weighted mass; chemical potential eliminated through the graph |
| Complete cold cost | 5 h 58 min on a 48 GiB RTX 3090; peak active allocation 17.66 GiB |

The graph switch preserves weights, SOAP state, optimizer clock and all
1024 active geometry identities. Training samples 11856 distinct geometry
identities over both stages. Workers construct geometry, known initial data
and operators only; no evolved fields enter a gradient batch.

## Independent FEM generalization

Before new predictions, freeze the current step-34000 model and the
historical fixed-pool step-40000 control. The 64 new geometries are disjoint
from training, the 34-case native selection set and previous benchmarks.
They use the same geometry prior, ambient initial texture and physical
parameters; the results do not measure new-parameter or new-initial-field
generalization.

At the original physical triangle centroids and five times
\(0,0.75,1.5,2.25,3\), compute each sample's equal-query phase-only pooled
relative L², then summarize across geometries.

| Frozen model on the same new 64 cases | Mean | Median | P95 | Worst | Below 5% |
|---|---:|---:|---:|---:|---:|
| Fixed-pool cold 40k, width 256 | 5.0250% | 4.3430% | 10.2770% | 11.6107% | 43/64 |
| Rolling coarse/fine cold 34k, width 384 | **4.6871%** | **4.1328%** | **9.0438%** | 11.9636% | 44/64 |

The current terminal mean is 4.7824%. Its mean's approximate geometry-bootstrap
95% interval is **4.1927–5.2217%**. Twenty cases exceed 5%; neither a
population-mean-below-5% claim nor an all-case guarantee is established.
The paired mean gain is **0.3379 percentage points**, with a 95% interval of
**−0.0393 to +0.7257**; 34 cases improve and 30 worsen. This independently
measured advantage is weaker than on the six reused FEM cases. Width,
geometry sampling and graph schedule change together, so this is a combined
recipe comparison rather than an isolated rolling-sampling experiment.

<figure>
  <a href="assets/case-coverage/spinodal-evolution.png"><img src="assets/case-coverage/spinodal-evolution.png" width="2007" height="1062" alt="Rolling PINO phase fields, dashed FEM zero contours and per-frame relative errors at five times for the best, lower-middle and worst independent test geometries"></a>
  <figcaption><strong>Main figure.</strong> The rolling 34k PINO phase evolves from time 0 to 3 in increments of 0.75. Each triangle shows its centroid prediction on a fixed color scale from −1 to 1. Below each panel is the instantaneous phase relative L² error against independent FEM on the evaluated centroids. The Best, Middle and Worst rows correspond to draws 2000060, 2000031 and 2000055. Their pooled phase errors are 1.9932%, 4.0138% and 11.9636%, placing them 1st, 32nd and 64th among the 64 unseen geometries. <a href="assets/case-coverage/spinodal-evolution.pdf">Editable PDF</a> · <a href="https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_best_nonlocal_table_main.json">Checkpoints and per-frame errors</a>.</figcaption>
</figure>

<figure>
  <a href="assets/case-coverage/spinodal-terminal24.png"><img src="assets/case-coverage/spinodal-terminal24.png" width="2007" height="1299" alt="Terminal PINO phase for 24 perforated geometries with dashed FEM zero contours."></a>
  <figcaption>At t = 3, color shows the PINO phase at each triangle centroid. Dashed lines trace the FEM zero contour, reconstructed on the physical mesh using area-weighted averages at the vertices. White cutouts mark the holes. Samples 1–24 span evenly spaced positions in the 64 sorted draw IDs, including both endpoints. The relative L² error uses the original centroid values at t = 3. <a href="assets/case-coverage/spinodal-terminal24.pdf">Editable PDF</a> · <a href="assets/case-coverage/spinodal-terminal24.csv">Draw IDs, field sources and errors (CSV)</a>.</figcaption>
</figure>

[Phase-error distributions across cases (PDF)](assets/spatial-method-phase-errors/phase-error-violins.pdf) ·
[All 64 Spinodal IDs, ranks and FEM errors (CSV)](assets/case-coverage/spinodal-errors.csv).

All 64 local references use the independent mixed-P2, BE-started BDF2 solver.
Each passes spatial/time and physical checks: maximum phase space/time gaps
0.9369%/0.0010801%, positive-time chemical space gap 1.3730%, mass drift below
4.62e-16 and no saved energy increase. Six cases require the additional
0.025/0.018 space pair. All 204 integrations take 2 h 7 min 30 s with eight
CPU processes; FEniCS exits before JAX GPU inference starts.

Re-scoring identical predictions against the retained spatially coarser
reference changes the paired mean gain from 0.3379 to 0.3201 percentage
points; below-five counts remain 44/43. Reference-resolution sensitivity
is much smaller than the observed geometry-sampling uncertainty in this gap.
The current PINO conserves its weighted mass to 2.39e-8 and dissipates saved
graph energy on all 64 cases. Hole-wall mean error is 6.1723%, while the
interior mean is 4.7027%, using separately named volume-weighted norms.

<span id="spatial-method-comparison"></span>

## Direct solver agreement with FEM

On the same six reserved geometries, the mean space-time phase error of direct
nonlocal integration against local FEM fell from **31.73%** on the original
graph \((\delta=0.11, h\approx0.035)\) to **2.07%** on the calibrated compact
graph \((\delta=0.016, h=0.012)\). Both solves used the same initial field,
physical parameters and evaluation queries. This comparison measures the
effect of changing the spatial discretization before fitting a network.
[Per-geometry results and refinement checks](https://github.com/NanxiiChen/nonlocal-pino/blob/main/docs/tasks/archive/spinodal-spatial-only-bdf.md#compact-direct-controls).

The earlier 50,000-update PINO comparison used the original graph and eight
development geometries. Its [archived tables and figures](https://github.com/NanxiiChen/nonlocal-pino/blob/7f45d1e8fb617519bcbd642c8489b9daa631507b/examples/confined_ch2d/README.md#spatial-method-accuracy-and-cost)
document that baseline.

On the current 64 independent FEM tests, the Nonlocal checkpoint at 34,000
updates and the FEM weak-form PINO checkpoint at 35,000 updates have mean
phase errors of 4.6871% and 5.7118%, respectively. The checkpoints use
different network widths and training schedules. The
[five-case phase distribution](index.html#additional-spatial-method-comparison)
shows the two distributions and leaves the AD position empty because its
comparison budget was infeasible within the allocated runtime.

## How closely does the frozen PINO reproduce its graph solver?

The historical **5.34%** was the mean over six reused geometries (draws 1025–1030).
We evaluated the same rolling 34,000-step checkpoint on all **64 held-out geometries** from the FEM test. For each geometry we integrated its calibrated training graph with BDF, reconstructed the phase at the original triangle centroids using visible-neighbor quadratic fits, and compared with the frozen PINO at those same points. Each geometry contributes one phase relative L² over all five saved times. The second field in each row is the reference.

| Mean phase error | Original 6 | Held-out 64 |
|---|---:|---:|
| PINO vs. calibrated graph BDF | 5.3384% | **4.5525%** |
| Calibrated graph BDF vs. local FEM | 2.0678% | 1.8182% |
| PINO vs. local FEM | 5.4429% | 4.6871% |

For PINO vs. graph BDF the median was 3.9272%, the 95th percentile was 9.6261%, and the largest error was 12.2677% (draw 2000028). The PINO-to-graph error exceeded the graph-to-FEM error on 63 of 64 geometries. This points to room for a better network fit to the calibrated graph. The three relative norms have different reference fields and cannot be added to apportion error. Using a cubic reconstruction gave a mean PINO-to-graph error of 4.5527%.

[Per-geometry scores (CSV)](assets/spinodal_calibrated_bdf64.csv) · [Summary, time-resolved scores and direct-solver checks (JSON)](assets/spinodal_calibrated_bdf64.json).

## Current FEM and PINO fields

<figure>
  <a href="assets/confined_ch2d_online_fields.png"><img src="assets/confined_ch2d_online_fields.png" width="2007" height="1393" alt="FEM phase, PINO phase with the FEM zero contour, and signed phase error at t = 3."></a>
  <figcaption>At t = 3, the three rows follow the main figure’s ranking. FEM and PINO share the phase scale from −1 to 1. Dashed lines on the PINO fields mark the FEM zero contour. The right column shows the signed difference Δφ = PINO − FEM on a separate scale from −0.2 to 0.2. All colors use the original centroid values. <a href="assets/confined_ch2d_online_fields.pdf">Editable PDF</a>.</figcaption>
</figure>

<figure>
  <a href="assets/confined_ch2d_online_comparison.png"><img src="assets/confined_ch2d_online_comparison.png" width="2007" height="779" alt="Empirical CDF and paired phase-error scatter for both frozen models on the 64 new geometries"></a>
  <figcaption>All 64 paired errors for the fixed-pool and rolling models. The empirical CDF uses raw error ratios, with a dotted line at 0.05. The scatter diagonal denotes equal errors. <a href="assets/confined_ch2d_online_comparison.pdf">Editable PDF</a>.</figcaption>
</figure>

## Training monitors and reproduction

<figure>
  <a href="assets/confined_ch2d_online_native_convergence.png"><img src="assets/confined_ch2d_online_native_convergence.png" width="2007" height="744" alt="Two native progress monitors across coarse and fine training stages"></a>
  <figcaption>Two fixed native progress monitors1024/1031 and their mean. Each panel uses its own measured stage-training clock. These curves are not the64-case FEM test error or the34-case checkpoint-selection mean. <a href="assets/confined_ch2d_online_native_convergence.pdf">Editable PDF</a>.</figcaption>
</figure>

The two native progress monitors, fixed 34-case native checkpoint-selection
cohort and final new 64-case FEM acceptance cohort have separate roles.
The selected checkpoint is the fixed final step 34000. No update or model
selection uses the new FEM cohort.

The validated compact rolling schedule currently uses the research trainer.
The production command at the end of this chapter retains its historical
recipe. See the [exact cold/coarse/fine commands](https://github.com/NanxiiChen/nonlocal-pino/blob/main/docs/tasks/archive/spinodal-online-cold-jvp.md),
[all 64 case errors and FEM reproduction](https://github.com/NanxiiChen/nonlocal-pino/blob/main/docs/tasks/archive/spinodal-unseen64-fem.md),
[publication manifest and full settings](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/spinodal_online_publication.json),
and [paired numerical comparison](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/spinodal_unseen64_fem_comparison.json).

## Historical native-reference fields

<figure>
  <a href="assets/confined_ch2d.png"><img src="assets/confined_ch2d.png" width="2007" height="1009" alt="Best, middle and worst phase-error geometries from all eight reserved inputs with native nonlocal reference contours"></a>
  <figcaption>The original 50,000-step model: Best / Middle / Worst are geometries 1027 / 1025 / 1026 from all eight reserved inputs. Ranking uses equal-point, phase-only relative L² over all five times and original cell centers; Middle is the lower central actual sample. Columns show t* = 0, 0.75, 1.5, 2.25 and 3. Colors show predicted phase; dashed curves are native nonlocal φ = 0 interfaces. Panel labels give instantaneous original-cell errors; display interpolation does not enter either metric. <a href="assets/confined_ch2d.pdf">Editable PDF</a> · <a href="https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_ranked_main_preview.json">Selection and reproduction</a>.</figcaption>
</figure>

## Historical native-reference results

Direct integration of the graph dynamics is time-refined. Physical cell areas weight field errors over five saved snapshots. The eight development geometries were reserved from training and reused in configuration studies.

| Mean relative \(L^2\) against direct nonlocal | Pooled | Terminal |
| --- | ---: | ---: |
| Phase, 8 development geometries | 4.8329% | 5.1935% |
| Chemical potential, same 8 geometries | 10.7329% | 14.2757% |
| Phase, 16 frozen historical training-domain monitors | 5.0529% | 5.4186% |

The worst development phase errors are 9.5686% pooled and 10.5862% terminal. The historical fixed-bank and rolling-pool experiments also differ in network size or starting stage. The two cohorts in the table assess coverage and fit without isolating the causal effect of rolling the pool.

## Historical production entrypoint

| Component | Historical production setting |
| --- | --- |
| Network | Two point streams, width 256, four heads, four spatial cross-attention blocks, three time-FiLM layers |
| Geometry | Gmsh target spacing 0.035, horizon 0.11, padding 1,536 nodes and 128 neighbors |
| Known-input pool | 1,024 initial slots, six CPU workers, 32 replacements every 100 updates |
| Samples per update | 16 geometries and 16 positive times plus the initial time |
| Optimizer | SOAP, 50,000 cold updates, initial \(10^{-3}\), \(\beta_1=\beta_2=0.9\), ordinary FP32 |

The selected run took 102.26 min and peaked at 20.43 GiB active allocation on RTX 6000D. It sampled 15,994 new online geometries. The operator predicts a full time interval; the repository also has a separate single-problem time-window example.

~~~bash
source .venv/bin/activate
python -m examples.confined_ch2d.train \
  --config=examples/confined_ch2d/configs/train_operator.py
~~~

Use the prepared 1,024-slot input bank and separate evaluation bank. See the [example configuration and native reference preparation notes](https://github.com/NanxiiChen/nonlocal-pino/blob/main/examples/confined_ch2d/README.md#geometry-operator-sota).
