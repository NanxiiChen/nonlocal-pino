A droplet passes through a different constriction in each channel. The featured PINO uses a nonlocal graph to enforce zero diffusive exchange across the walls while allowing the droplet to leave through the outlet. On 64 held-out channels its mean phase error against independent FEM is **1.6717%**. The explicit-Neumann control gives similar phase accuracy and smaller velocity and pressure errors. [Field evolution](#field-evolution) · [Boundary comparison](#scalar-boundary-comparison).

## Setup and boundary data

The undeformed channel is \(4\times1\). Its two walls use independent sets of eight quartic B-spline coefficients and a compact \(C^3\) taper on \(x\in[1.15,2.75]\). Proposals preserve straight ends and a minimum aperture in \([0.55,0.70]\). The common initial droplet has center \((0.8,0.5)\), radius 0.22 and diffuse thickness parameter 0.05. Its phase is negative in the droplet and positive in the carrier.

The inlet supplies a ramped parabolic velocity and carrier phase. Solid walls are no-slip with neutral wetting and zero chemical flux. The outlet has zero traction and zero normal gradients of phase and chemical potential. The traction condition supplies the pressure reference.

<figure>
  <a href="assets/channel_nsch2d-setup.png"><img src="assets/channel_nsch2d-setup.png" width="1299" height="767" alt="Orange initial droplet in blue carrier fluid between independently randomized gray channel walls"></a>
  <figcaption>Independent wall profiles vary the constriction and asymmetry. The initial droplet and driving remain fixed; arrows indicate driving direction, not a predicted velocity field. <a href="assets/channel_nsch2d-setup.pdf">Editable PDF</a>.</figcaption>
</figure>

## Governing equations and scaling

The constant-density and constant-viscosity model couples incompressible Navier–Stokes and Cahn–Hilliard through capillary forcing and conservative phase advection.

$$
\begin{aligned}
\rho(\mathbf u_t+\mathbf u\cdot\nabla\mathbf u)
   &=-\nabla p+\eta\Delta\mathbf u-\phi\nabla\mu,\\
\nabla\cdot\mathbf u&=0,\\
\phi_t+\nabla\cdot(\phi\mathbf u)&=M\Delta\mu,\\
\mu&=A(\phi^3-\phi)-\kappa\Delta\phi .
\end{aligned}
$$

In the modeled units, \(A=3\sigma/(2\sqrt{2}\epsilon)\), \(\kappa=A\epsilon^2\), \(\rho=1\), \(\eta=0.2\), \(\sigma=0.2\), \(\epsilon=0.05\) and \(M=0.0005\). The inlet mean speed reaches 0.2 after a one-unit ramp. The simulation ends at \(t=6\).

## Nonlocal residual and loss

The streamfunction lift defines \(\mathbf u=(\partial_y\psi,-\partial_x\psi)\). Its prescribed components impose the velocity data, stationary-wall velocity and section flux. The curl uses spatial AD and gives solenoidal velocity in the continuous representation. The phase lift imposes its initial and inlet data.

Let \(G_\delta\) denote the moment-corrected gradient and \(L_{\rm reg}\) the regional approximation of \(\Delta\). At free nodes, including the solid walls and the outlet, the two scalar residuals are

$$
\begin{aligned}
r_\phi &= \phi_t+\operatorname{div}_{G_\delta}(\phi\mathbf u)-M L_{\rm reg}\mu,\\
r_\mu &= \mu-A(\phi^3-\phi)+\kappa L_{\rm reg}\phi .
\end{aligned}
$$

Within the horizon \(\delta=0.075\), two fluid nodes exchange equal and opposite amounts whenever the line between them stays in the fluid. This gives zero exterior diffusive exchange at the solid walls and outlet. A one-horizon inlet collar supplies the prescribed values \(\phi=1\) and \(\mu=0\). Advection can still carry the droplet through the outlet. The five loss terms are the two scalar equations, the two momentum equations and outlet traction. The momentum terms use moment-corrected stencils. [Spatial discretization](spatial-calculus.html#moment-correction-in-the-channel).

## Field evolution

Each of the **64 held-out channels** has an independent mixed FEM trajectory evaluated at the same 3,840 points and 13 times from \(t=0\) to \(6\). At \(t=6\), the mean phase error is **1.9463%**. Samples 01–64 follow the original draw order (archived IDs 3–66). The tests were held out from training and checkpoint selection. [Held-out geometry plan](assets/case-coverage/channel-test64.json) · [FEM refinement checks](assets/case-coverage/channel-heldout64-validation.json).

<figure>
  <a href="assets/channel-natural64/channel-natural-ranked64.pdf"><img src="assets/channel-natural64/channel-natural-ranked64.png" width="2007" height="531" alt="Droplet phase at five times for Samples 13, 62 and 54, with the independent FEM interface superimposed on the natural-flux PINO field."></a>
  <figcaption><strong>Best, middle and worst phase trajectories.</strong> Samples 13, 62 and 54 rank first, 32nd and 64th. Their space-time errors are 0.9853%, 1.5577% and 2.6938%. Columns use normalized time t* = t/6, corresponding to physical times 0, 1.5, 3, 4.5 and 6. Color shows PINO phase and white contours trace the FEM interface. <a href="assets/channel-natural64/channel-natural-ranked64.pdf">Editable PDF</a> · <a href="assets/channel-natural64/channel-natural-ranked64.csv">All 64 ranks and errors at each time</a>.</figcaption>
</figure>

<figure>
  <a href="assets/channel-natural64/channel-natural-midpass24.pdf"><img src="assets/channel-natural64/channel-natural-midpass24.png" width="2007" height="1263" alt="Natural-flux PINO phase in 24 channels at time 4 with white dashed FEM contours."></a>
  <figcaption><strong>Droplet passage through the constriction at time 4.</strong> Samples 1–24 follow the first 24 test draws (IDs 3–26). Color shows the PINO phase and white dashes trace the independent FEM zero contour. The mean phase error at this time is 2.1505% for the 24 shown and 2.1598% for all 64. The three original controls determined the display time before the 64 held-out channels were scored. The relative L² error below each panel uses all 3,840 phase samples at t = 4. <a href="assets/channel-natural64/channel-natural-midpass24.pdf">Editable PDF</a> · <a href="assets/channel-natural64/channel-natural-fields.json">Field sources, errors and reproduction</a>.</figcaption>
</figure>

## Held-out phase error distribution

<figure>
  <a href="assets/spatial-method-phase-errors/phase-error-violins.pdf"><img src="assets/spatial-method-phase-errors/phase-error-violins.png" width="1594" height="803" alt="Five distributions of 64 space-time phase errors each, including the natural-flux channel PINO against independent FEM."></a>
  <figcaption>The median space-time phase error across the 64 channels is 1.5623%, with observed errors from 0.9853% to 2.6938%. The log axis gives relative error as a ratio (0.01 = 1%). Solid lines mark medians and dashed lines mark quartiles. <a href="assets/spatial-method-phase-errors/phase-error-violins.pdf">Editable PDF</a> · <a href="assets/spatial-method-phase-errors/phase-error-violins.csv">All 320 geometry errors</a>.</figcaption>
</figure>

<span id="references-and-comparisons"></span>

## Scalar boundary comparison

The natural-flux model is featured here because it uses the same visible-pair treatment of insulating scalar boundaries as the other regional diffusion cases. The earlier explicit-Neumann PINO supplies a matched control. It used four penalties on the wall and outlet normal derivatives of \(\phi\) and \(\mu\). Both runs started from the same network and optimizer state and used the same rolling geometry and time draws for all 20,000 updates (seed 42).

| Mean space-time error against FEM | Natural scalar flux | Explicit Neumann | Channels with lower error under natural flux |
|---|---:|---:|---:|
| Phase | 1.6717% | 1.7173% | 35/64 |
| Joint velocity | 1.8286% | 1.5754% | 0/64 |
| Pressure | 10.0961% | 7.5439% | 9/64 |
| Chemical potential | 16.5849% | 16.3999% | 35/64 |

Phase accuracy is similar. The paired mean difference (natural minus explicit) is −0.0456 percentage points, with a 95% bootstrap interval of −0.1029 to +0.0127 across geometries for these fixed weights. The explicit control has lower velocity error on all 64 channels and lower pressure error on 55. [Per-geometry paired errors](assets/channel-natural64/paired-heldout64.csv) · [Experiment and numerical audit](assets/channel-natural64/channel_natural_neumann20k.json).

The boundary diagnostics answer two different questions. In the **discrete diffusion budget**, pairwise exchanges cancel: summing over all free nodes recovers the prescribed inlet exchange to within \(1.05\times10^{-15}\) in FP64. For the **continuous neural field**, the RMS wall-normal diffusive flux \(M|\partial_n\mu|\) on one development geometry was \(1.864\times10^{-3}\) for natural closure and \(1.961\times10^{-4}\) for explicit Neumann. This measurement used 512 independent points per sidewall at five times. The graph enforces zero cross-wall exchange, while the explicit penalty gave the smaller classical wall derivative.

<span id="fem-pino-comparison"></span>

## Three-method comparison

The natural-flux PINO, local AD PINO and FEM PINO share the width-192 network, hard output lifts, time JVP, rolling inputs and 20,000-update SOAP schedule. Local AD samples 2,048 interior queries per geometry and evaluates explicit losses on 192 boundary queries. FEM PINO uses four mass-diagonally weighted weak equations with natural scalar flux and outlet traction. Its 15,633-node mesh uses quadratic interpolation for phase, chemical potential and velocity and linear interpolation for pressure. Each PINO is scored against the independent time-integrated FEM solution.

| Mean relative L² across 64 channels | Natural-flux Nonlocal PINO | Local AD PINO | FEM PINO |
|---|---:|---:|---:|
| Phase | 1.6717% | 2.1572% | 4.7792% |
| Joint velocity | 1.8286% | 2.1531% | 4.5227% |
| Pressure | 10.0961% | 12.6387% | 11.5487% |
| Chemical potential | 16.5849% | 18.4433% | 45.8401% |

Each entry averages 64 geometry-level relative L² errors with equal weight. Phase uses all 13 times. Velocity combines both components in one norm, and velocity, pressure and chemical potential use the 12 positive times. The natural-flux PINO has the lowest mean across these three methods in all four fields in this run. It has the lowest phase error on 60 of 64 channels and the lowest velocity error on all 64. The FEM chemical potential changes by a mean of 12.54% under time refinement and 2.43% under mesh refinement, limiting the precision of comparisons for that field.

<figure>
  <a href="assets/channel-natural64/channel-natural-distribution64.pdf"><img src="assets/channel-natural64/channel-natural-distribution64.png" width="2007" height="708" alt="Error distributions of the natural-flux, local AD and FEM PINOs on the same 64 held-out channels for four predicted fields."></a>
  <figcaption>Each violin contains 64 geometry-level relative errors for one field and method. Dashed segments mark the median and quartiles. The axis shows error ratios on a log scale (0.01 = 1%). Smoothed tails may extend beyond the observed range. <a href="assets/channel-natural64/channel-natural-distribution64.pdf">Editable PDF</a> · <a href="assets/channel-natural64/channel-natural-distribution64.csv">All 768 held-out field errors</a>.</figcaption>
</figure>

<figure>
  <a href="assets/channel-natural64/channel-natural-convergence.pdf"><img src="assets/channel-natural64/channel-natural-convergence.png" width="2007" height="708" alt="Development errors at 41 checkpoints for the natural-flux, local AD and FEM PINOs, with each run's elapsed training time and hardware."></a>
  <figcaption>Training progress on one development channel, evaluated every 500 updates. Thin lines show raw errors and thick lines show local-linear LOWESS fits in log-error space (span 0.22). Shading gives approximate pointwise 95% intervals for the fitted trends from 2,000 circular-block bootstrap replicates of length four. The three runs used different GPU configurations. <a href="assets/channel-natural64/channel-natural-convergence.pdf">Editable PDF</a> · <a href="assets/channel-natural64/channel-natural-convergence.csv">All 41 evaluations</a> · <a href="assets/channel-natural64/comparison-figures.json">Comparison sources</a>.</figcaption>
</figure>

## Implementation and reproduction

| Component | Natural-flux run |
|---|---|
| Network | Width 192, four heads, two spatial cross-attention blocks, three time-FiLM layers |
| Mesh and horizon | \(192\times80\) subdivisions, 15,633 nodes, \(\delta=0.075\) |
| Batch | Eight geometries split evenly over two GPUs, all 36 stratified times per GPU |
| Rolling pool | 16 slots, two CPU workers, replace two slots every 50 updates |
| Optimizer | SOAP, 20,000 cold updates, \(10^{-3}\) to \(10^{-5}\), FP32 |
| Measured cost | 4.76 h elapsed on two RTX 6000D GPUs, 74.43 / 74.37 GiB peak active memory |

The explicit-Neumann control took approximately 9.18 h on one RTX PRO 6000. Local AD and FEM PINO took 10.16 h and 8.03 h on a single RTX PRO 6000. The two-GPU time is a resource measurement for the featured run. [Timing protocol](training.html#cold-training-wall-clock-cost).

To reproduce the featured run with the prepared random-wall evaluation bank, select the natural-flux configuration explicitly. Use a fresh output directory.

~~~bash
source .venv/bin/activate
study=/root/autodl-tmp/tf-logs/channel-natural-neumann-replay
CUDA_VISIBLE_DEVICES=0,1 XLA_CLIENT_MEM_FRACTION=.98 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  JAX_COMPILATION_CACHE_DIR="$study/probes/jax-cache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -u -m examples.channel_nsch2d.train \
    --config=examples/channel_nsch2d/configs/train_operator_natural_neumann_dual.py --seed=42 \
    --config.log.log_dir="$study" --config.log.run_name=training --config.train.microbatch.size=36
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m scripts.evaluate_channel_wall64 --run "$study/training" --output "$study/final64"
~~~

The no-argument training configuration reproduces the explicit-Neumann control. The original three reserved channels (IDs 0–2) appear in the historical checkpoint studies. [Historical field gallery](assets/channel_nsch2d.pdf) · [Original three-channel comparison](assets/channel_nsch2d_three_method_distribution.pdf) · [Earlier explicit-Neumann three-method evaluation on all 64 channels](assets/channel_three_method64.json).
