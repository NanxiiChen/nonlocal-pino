The operator predicts three-dimensional interface retreat for a family of initial ellipsoids. The phase field is near \(+1\) in ice and \(-1\) in water.

## Setup and boundary data

The cube \([-50,50]^3\) maps to \([0,1]^3\), and the physical horizon is 5 s. Normalized semiaxes are sampled independently from \([0.24,0.36]\), center coordinates from \([0.45,0.55]\), and the orientation is Haar-random. With the signed Euclidean distance \(d_E\) positive inside the ellipsoid, the initial profile is \(\tanh(d_E/(\sqrt{2}\epsilon^*))\). The training graph has no exterior exchange. The local FD reference imposes homogeneous Neumann data with mirrored ghost points on each face.

<figure>
  <a href="assets/icemelting3d-setup.png"><img src="assets/icemelting3d-setup.png" width="1771" height="1470" alt="An ice-blue initial ellipsoid surrounded by pale water in the fixed cube"></a>
  <figcaption>Initial center, semiaxes and orientation vary; the cube and coefficients are fixed. Shading distinguishes ice and water, not temperature. <a href="assets/icemelting3d-setup.pdf">Editable PDF</a>.</figcaption>
</figure>

## Governing equations and scaling

Let \(F(\phi)=(1-\phi^2)^2/4\). Its derivative \(\phi^3-\phi\) gives the double-well term. The driving term uses \(\sqrt{2F}=(1-\phi^2)/\sqrt{2}\) on \([-1,1]\).

$$
\partial_t\phi=M\left[\Delta\phi-\frac{\phi^3-\phi}{\epsilon^2}\right]
-\lambda\,\frac{1-\phi^2}{\sqrt{2}\epsilon}.
$$

Set \(\mathbf x^*=(\mathbf x+50)/L_c\), \(t^*=t/T_c\), \(\epsilon^*=\epsilon/L_c\), and \(\lambda^*=\lambda T_c/L_c\). The coefficients are

$$
N_1=\frac{MT_c}{L_c^2},\qquad
N_2=\frac{N_1}{(\epsilon^*)^2},\qquad
N_3=\frac{\lambda^*}{\sqrt{2}\epsilon^*}.
$$

The selected setup uses \(L_c=100\), \(T_c=5\,\mathrm{s}\) and \(\epsilon^*=0.0225\).

## Nonlocal residual and loss

Use \(D_\delta\approx-\Delta^*\). The physical residual is \(r_\phi=\phi_{t^*}+N_1D_\delta\phi+N_2(\phi^3-\phi)+N_3(1-\phi^2)\). A hard latent lift supplies the initial condition for every sampled shape.

$$
u_\theta(\mathbf x,t^*)=\frac{d_E(\mathbf x)}{\sqrt{2}\epsilon^*}
    +t^*N_\theta(\mathbf x,t^*),\qquad
\phi_\theta=\tanh u_\theta .
$$

Since \(\partial_{t^*}\phi=(1-\phi^2)\partial_{t^*}u\), the transformed residual at a node has the exact factorization \(r_\phi=(1-\phi_i^2)r_u\) for finite \(u_i\).

$$
(r_u)_i=\partial_{t^*}u_i+
N_1\sum_j w_{ij}
\frac{\sinh(u_i-u_j)\cosh u_i}{\cosh u_j}
-N_2\tanh u_i+N_3 .
$$

The edge formula follows from the difference of two hyperbolic tangents divided by the output Jacobian at node \(i\). Log-domain arithmetic evaluates the cosh ratio without dividing by a saturated rounded phase value. The loss minimizes the transformed absolute residual on the core nodes. The hard lift supplies the exact initial phase without an IC penalty.

## Field evolution

<figure>
  <a href="assets/icemelting3d.pdf"><img src="assets/icemelting3d.png" width="2007" height="874" alt="Ice retreat in ellipsoids 57, 19 and 56, pairing 3D PINO surfaces and XY slices over five times."></a>
  <figcaption>At each time, the left view shows the predicted 3D ice surface (φ = 0) and the right view shows the predicted phase on the central XY slice (z* = 64/127). The dashed line traces the φ = 0 contour of the local FD solution on that slice. Rows show the best, lower-middle and worst of 64 test ellipsoids (57, 19 and 56) for the final 10,000-step Nonlocal PINO from the continuous-JVP run. Surface visualizations use 128³ queries, and panel errors use 24³ volume queries at the displayed time. Ranking pools all five saved times from 0 to 5 s. <a href="assets/icemelting3d.pdf">Editable PDF</a> · <a href="https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_best_nonlocal_table_main.json">Checkpoint, ranking and scores</a>.</figcaption>
</figure>

The terminal fields, solid fractions and per-sample errors use the same 10,000-step continuous-JVP weights as the main figure.

<figure>
  <a href="assets/case-coverage/icemelting3d-solid-fraction.pdf"><img src="assets/case-coverage/icemelting3d-solid-fraction.png" width="2007" height="862" alt="PINO and FD ice volume fractions for 64 ellipsoids over five saved times"></a>
  <figcaption>Ice volume fraction counts nodes with positive phase on the same 128³ cube. Thin lines show all 64 trajectories and the heavier lines give the medians. The right panel shows PINO minus FD in percentage points. At 5 s, 47 PINO predictions and 36 FD solutions retain ice. The largest FD remnant occupies 0.310% of the cube. <a href="assets/case-coverage/icemelting3d-solid-fraction.pdf">Editable PDF</a> · <a href="assets/case-coverage/icemelting3d-solid-fraction.csv">All 320 observations (CSV)</a>.</figcaption>
</figure>

<figure>
  <a href="assets/case-coverage/icemelting3d-terminal24.pdf"><img src="assets/case-coverage/icemelting3d-terminal24.png" width="2007" height="1535" alt="PINO phase at 5 s on 24 central XY slices with dashed FD zero contours where ice intersects the slice."></a>
  <figcaption>At 5 s, color shows the predicted phase on the central XY slice (z* = 64/127), enlarged to the middle 40% of each axis. Samples 1–24 are evenly spaced in test-ID order. Dashed lines mark the FD zero contour in 10 slices. In the FD solution, the remaining ice lies outside the slice in Samples 5, 10, 15 and 23. The other 10 cases without a contour have melted completely. Each relative L² error compares the predicted phase with FD on the full 24³ volume grid at 5 s. <a href="assets/case-coverage/icemelting3d-terminal24.pdf">Editable PDF</a> · <a href="assets/case-coverage/icemelting3d-terminal24.csv">Sample IDs, FD ice states and errors (CSV)</a>.</figcaption>
</figure>

<p><a href="assets/spatial-method-phase-errors/phase-error-violins.pdf">Phase-error distributions across cases (PDF)</a> · <a href="assets/case-coverage/icemelting3d-phase-errors.csv">Phase errors for all 64 test samples (CSV)</a> · <a href="assets/case-coverage/icemelting3d-phase-errors.pdf">Per-sample error figure (PDF)</a>.</p>

## References and comparisons

The independent local reference solves the driven Allen–Cahn equation on a
128³ Cartesian grid. It uses a centered seven-point Laplacian, homogeneous
Neumann data and float64 RK4 with nondimensional step 0.0125. The 64 test
ellipsoids use the same prescribed initial fields, diagnostic coordinates and
five saved times as the frozen PINO. Three cases were checked with a nested
255³ grid and a halved time step. Case 005 was also compared with the archived
local CG2 result.

The featured continuous-JVP checkpoint averages **0.1066% pooled and 0.1778%
terminal phase error** against FD. [Per-ellipsoid errors](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_best_nonlocal_table_main.json).

The earlier seed-43 rolling 10k checkpoint in the paired reference study
averages 0.2244% pooled and 0.2837% terminal phase error against FD. Its
central-slice averages are 0.5573% pooled and 0.8384% terminal. The same
volume predictions scored 0.0980% pooled and 0.1588% terminal against direct
nonlocal. [Paired per-shape comparison](assets/melting-pino-fd-evaluation.json).

| Pool, cold 10,000 updates | FD pooled phase L2 | FD terminal phase L2 | Warm effective median |
| --- | ---: | ---: | ---: |
| Fixed | 0.1449% | 0.2253% | 16.26 ms |
| Rolling | 0.2244% | 0.2837% | 16.68 ms |

Both arms share runtime seed 43, initial model/Adam state, input shapes and
time draws. The timings come from the original RTX 4090 runs. Across the
five late checkpoints, FD pooled error favors rolling three times and fixed
twice.

| Earlier 5,000-step optimizer control | FD pooled phase L2 | FD terminal phase L2 | Warm synchronized update |
| --- | ---: | ---: | ---: |
| Adam | 0.1391% | 0.1595% | 22.43 ms |
| SOAP | 0.1800% | 0.2386% | 33.66 ms |

The optimizer table extends the original eight-input comparison to the same
64 FD tests. [Original study and direct-reference results](https://github.com/NanxiiChen/nonlocal-pino/blob/main/docs/tasks/archive/melting-operator-soap.md).

## Three-method comparison

These matched controls use the same width 48 backbone, 16 online initial
ellipsoids, eight shared random times, rolling 256 cores, hard latent initial
condition and Adam 10k recipe. Nonlocal uses the complete truncated graph rows.
FEM PINO uses sampled assembled P1 lumped weak rows from six Kuhn tetrahedra
per Cartesian cell, with natural homogeneous Neumann boundaries. Local AD uses
network coordinate derivatives and analytic derivatives of the prescribed
Euclidean initial distance, with 96 explicit physical no-flux face samples per
update. The original initial data are retained. Time derivatives remain JVPs.
FEM PINO is a trained neural operator, distinct from a numerical FEM reference.

The three cold runs used matched initial states and actual condition, time
and core draws. The table scores the final seed-42 checkpoints on 64
independent local FD reference trajectories.

| Method | FD pooled phase L2 | FD phase L2 at 5 s | Separate local FEM case 005, pooled |
| --- | ---: | ---: | ---: |
| Nonlocal | 0.1767% | 0.1154% | 0.1928% |
| Local AD | 0.1302% | 0.2025% | 0.1208% |
| FEM PINO | 0.0911% | 0.1411% | 0.0671% |

<figure>
  <a href="assets/icemelting3d_three_method_fd_physical_time.pdf"><img src="assets/icemelting3d_three_method_fd_physical_time.png" width="1003" height="708" alt="Phase error versus physical time for the final three Melting PINOs against FD"></a>
  <figcaption>Mean relative phase error over 64 ellipsoids at each saved physical time. Each curve uses a single final 10,000-step checkpoint. <a href="assets/icemelting3d_three_method_fd_physical_time.pdf">Editable PDF</a>.</figcaption>
</figure>

<figure>
  <a href="assets/icemelting3d_three_method_fd_distribution.pdf"><img src="assets/icemelting3d_three_method_fd_distribution.png" width="1003" height="708" alt="Pooled FD phase error distributions for three Melting PINOs"></a>
  <figcaption>Each violin pools all five times into one norm per geometry across 24³ volume queries. Quartiles use the observed errors. The smooth tails show the log-space density estimate. <a href="assets/icemelting3d_three_method_fd_distribution.pdf">Editable PDF</a>.</figcaption>
</figure>

FEM PINO has the lowest FD pooled mean. Nonlocal has the lowest mean at 5 s.
The CG2 comparison is a separate one-case accuracy check. The historical
direct-reference training curves are documented in the
[original comparison manifest](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_three_method_figures.json).

| Method | Cold training process | Warm inclusive median | Active peak |
|---|---:|---:|---:|
| Nonlocal | 6.89 min | 15.81 ms | 1.45 GiB |
| Local AD | 10.37 min | 25.17 ms | 1.70 GiB |
| FEM PINO | 7.35 min | 16.16 ms | 1.31 GiB |

All three runs used the same RTX PRO 6000 Blackwell Server Edition
(UUID `GPU-85fe6412-636e-5d3c-d5f0-d1e9523c3faa`). Cold time includes setup,
compilation, preparation, all in-training evaluations and final native prediction
saving. It excludes reference generation and the separate final audit. The warm
inclusive median sums synchronized update, condition preparation and spatial
preparation/transfer after the first step; it excludes evaluation and is not
an isolated derivative-kernel timing. Active peaks are allocator arrays, not
the much larger reserved memory pool. AD retains common core/halo preparation
for exact input matching, though its PDE evaluates only 256 cores and 96 face
points. Nonlocal is faster than AD here; sampled FEM PINO has similar warm
cost to Nonlocal and does not need full-mesh network evaluation.

[FD figure data and provenance](assets/melting-fd-ablation-figures.json) ·
[Original resource record](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/melting_three_method_resources.json).

## Time-feature fusion comparison

This completed comparison keeps nonlocal spatial derivatives, time JVP,
width 48, 16 fresh ellipsoids per update, eight shared random times, rolling
256 core queries, the hard latent initial condition and Adam 10k. Decoder FiLM
uses spatial-only cross-attention followed by time modulation at every hidden
decoder layer. Joint queries project concatenated spatial/time Fourier features
into attention, followed by unmodulated decoder layers. Both encode each
initial volume once; the joint model repeats attention across times.

The common initial encoder/attention/spatial-projection/decoder arrays and all
actual condition/time/core draws pass exact checks. Time modules differ:
85,825 versus 71,665 stored numeric entries, including frozen frequencies,
with 70,849 shared entries. Full initial/optimizer trees are therefore not
identical and this is not an equal-capacity study. Both use final 10k weights
and all 64 test ellipsoids every 250 updates, including zero. Reference
trajectories enter evaluation only.

| Temporal conditioning | FD pooled phase L2 | FD phase L2 at 5 s | Separate local FEM case 005, pooled |
| --- | ---: | ---: | ---: |
| Decoder FiLM | 0.1767% | 0.1154% | 0.1928% |
| Joint (x,t) query | 0.1391% | 0.2152% | 0.1302% |

<figure>
  <a href="assets/icemelting3d_time_fusion_fd_physical_time.pdf"><img src="assets/icemelting3d_time_fusion_fd_physical_time.png" width="1003" height="708" alt="FiLM and joint-query FD phase error versus physical time"></a>
  <figcaption>Mean error on 64 ellipsoids at the five physical times from the final 10,000-step models. <a href="assets/icemelting3d_time_fusion_fd_physical_time.pdf">Editable PDF</a>.</figcaption>
</figure>

<figure>
  <a href="assets/icemelting3d_time_fusion_fd_distribution.pdf"><img src="assets/icemelting3d_time_fusion_fd_distribution.png" width="1003" height="708" alt="Pooled FD phase error distributions for FiLM and joint query"></a>
  <figcaption>One pooled phase error per test geometry. The violins show the log-space density with internal quartiles. <a href="assets/icemelting3d_time_fusion_fd_distribution.pdf">Editable PDF</a>.</figcaption>
</figure>

Joint query has the lower pooled error in this paired run. FiLM has the
lower 5 s error and used less time and active GPU memory.

| Temporal conditioning | Cold training process | Warm inclusive median | Active peak | Stored entries |
|---|---:|---:|---:|---:|---:|
| Decoder FiLM | 6.89 min | 15.81 ms | 1.45 GiB | 85,825 |
| Joint (x,t) query | 14.99 min | 60.44 ms | 9.36 GiB | 71,665 |

Both arms ran on the same RTX PRO 6000 Blackwell Server Edition
(UUID `GPU-85fe6412-636e-5d3c-d5f0-d1e9523c3faa`). Cold cost includes setup,
compilation, all in-training evaluations and final native-prediction saving,
excluding reference generation and the separate audit. Warm inclusive medians
sum synchronized loss/gradient/update, condition preparation and spatial transfer
after the first step; they exclude evaluation. Active peaks are allocator arrays,
not the reserved pool. The joint model uses fewer stored parameters yet processes
more attention queries; parameter count alone does not determine memory or cost.

[Direct checkpoint/configuration/figure provenance](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_time_fusion_figures.json)
and [reproduction guide](https://github.com/NanxiiChen/nonlocal-pino/blob/main/docs/PINO_COMPARISON_FIGURES.md#nonlocal-time-feature-fusion-controls).

## Training library size

At 10,000 updates, the lowest fixed-library mean came from **128 ellipsoids**
(0.1337%). The 256- and 512-ellipsoid runs had higher errors at this step.
Online sampling averaged **0.0995%** on the same 64 local FD tests.

<figure class="wide-figure">
  <a href="assets/electro_ice_budget.pdf"><img src="assets/electro_ice_budget.png" width="2007" height="708" alt="The Ice melting curve reaches its lowest fixed-library mean of 0.1337% at 128 ellipsoids. The dashed online line is at 0.0995%." loading="lazy"></a>
  <figcaption>Each blue point uses the lowest mean error among the fixed libraries tested up to that size. Panel (b) therefore carries the 128-ellipsoid result forward to 256 and 512. The table gives the actual error at each size. The dashed lines show online sampling. Panel (a) shows <a href="electropolish.html#fixed-initial-condition-library-size">Electropolishing</a>. <a href="assets/electro_ice_budget.pdf">Editable PDF</a> · <a href="assets/electro_ice_library_scores.csv">Per-input scores (CSV)</a>.</figcaption>
</figure>

| Training library size | Mean phase error at this size | Library used for the blue point |
|---|---:|---:|
| 32 | 0.2164% | 32 |
| 64 | 0.2434% | 32 |
| 128 | 0.1337% | 128 |
| 256 | 0.2469% | 128 |
| 512 | 0.2989% | 128 |

The five libraries used nested subsets of one bank. Each update drew
16 ellipsoids with replacement. The online run drew fresh ellipsoids.
All runs shared the seed-42 initialization, time samples and spatial
samples. The online checkpoint came from the JVP study below on a
different RTX 4090 and driver. Each error pools 13,824 volume points at
five times from 0 to 5 s before averaging over the 64 test inputs.
These rankings describe a single stopping step and can change with
further training.

## Time-derivative comparison

### Full time grid at each optimizer update

Five models trained from the same initialization (seed 42) for 10,000 updates
on one RTX 4090. JVP sampled eight continuous times per update. Each BDF2 model
evaluated the residual at every positive endpoint of its 16-, 32-, 64- or
128-interval grid, with backward Euler on the first interval.
Each test ellipsoid contributes one relative phase
\(L_2\) error pooled over five times from 0 to 5 s and 13,824 volume points,
using the independent local FD reference.

JVP had lower pooled error than every BDF2 setting on each of the 64
ellipsoids. It reached a mean of 0.0995% in 6.15 minutes. BDF2 gave
0.1630%, 0.3599%, 0.1847% and 0.1942% on increasingly fine grids. Complete BDF2
training times rose from 6.47 to 13.69 minutes across these grids.

<figure id="full-grid-training-time" class="wide-figure">
  <a href="assets/melting_ceramic_full_grid_time_log.pdf"><img src="assets/melting_ceramic_full_grid_time_log.png" width="2007" height="744" alt="JVP has the lowest mean error in both studies. It is fastest for ice melting. For ceramic corrosion, BDF2-16 and BDF2-32 finish sooner but have much larger errors." loading="lazy"></a>
  <figcaption>Panel (a) shows the 64 ice melting phase errors at each run’s wall time, including setup, compilation and monitoring. Both axes are logarithmic. Dashed lines mark the quartiles. Panel (b) shows the separate <a href="particle-corrosion.html#full-grid-training-time">ceramic corrosion study</a>. <a href="assets/melting_ceramic_full_grid_time_log.pdf">Editable PDF</a> · <a href="assets/melting-full-grid-time-figure.json">Ice melting data</a>.</figcaption>
</figure>

### Eight sampled times per optimizer update

Six cold runs used the same initialization, ellipsoid draws, spatial sampling
and exact initial field for 10,000 updates each. The loss differentiated its
latent field using either JVP or a uniform grid with backward Euler on the
first interval and BDF2 thereafter. Each update sampled eight times. The
reported error measures the physical phase against local FD solutions on
64 ellipsoids, at five times and 13,824 volume queries per geometry.

| Time derivative | Mean FD phase error | Cold time |
|---|---:|---:|
| Continuous JVP | 0.1066% | 780.9 s |
| BDF2, 25 intervals | 0.5270% | 818.5 s |
| BDF2, 50 intervals | 0.1970% | 795.0 s |
| BDF2, 100 intervals | 0.1455% | 800.2 s |
| BDF2, 150 intervals | 0.3235% | 854.3 s |
| BDF2, 200 intervals | 0.1489% | 768.4 s |

JVP gives the lowest FD pooled mean in this paired seed. BDF2-100 gives
the lowest 5 s mean. Cold times are the original RTX 4080 SUPER measurements
and include setup, compilation, training, the historical evaluation rounds
and final writes.

<figure>
  <a href="assets/icemelting3d_time_derivatives_fd.pdf"><img src="assets/icemelting3d_time_derivatives_fd.png" width="2007" height="755" alt="FD reference errors and measured cold time for continuous JVP and five BDF2 training grids"></a>
  <figcaption>The error panel uses one sample standard deviation across the 64 FD cases. The timing panel shows the recorded cold training measurements. <a href="assets/icemelting3d_time_derivatives_fd.pdf">Editable PDF</a> · <a href="assets/melting-fd-ablation-figures.json">Figure data</a>.</figcaption>
</figure>

## Implementation and reproduction

| Component | Selected setting |
| --- | --- |
| Condition | \(32^3\) volume, \(4^3\) patches, 512 tokens |
| Model | Width 48, four heads, two encoder blocks, three time-FiLM layers |
| Spatial work | \(128^3\) graph, horizon 0.01, 256 cores plus full halo, 32 initial sets and a background rolling FIFO |
| Background pool | One CPU worker, 32 prefetched sets, 1,792 node slots / 1,536 edges |
| Samples per update | 16 fresh ellipsoids and 8 shared times |
| Optimizer | Adam, \(10^{-3}\) initial rate, 10,000 updates, ordinary FP32 |

~~~bash
source .venv/bin/activate
JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 python -m examples.icemelting3d.train \
  --config=examples/icemelting3d/configs/train_operator.py
~~~

The preset uses the local FD bank of two monitoring and 64 test ellipsoids. The source README gives the CPU preparation commands for a fresh bank. See the [example source and full run notes](https://github.com/NanxiiChen/nonlocal-pino/blob/main/examples/icemelting3d/README.md#pino-overview).
