A fixed initial droplet is transported through a family of smooth constricted channels. The operator predicts the coupled phase, chemical potential, velocity and pressure.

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

Write \(G_\delta\) and \(L_\delta\) for the moment-corrected gradient and positive Laplacian described in [spatial calculus](spatial-calculus.html#moment-correction-in-the-channel). The interior phase and chemical rows are

$$
\begin{aligned}
r_\phi &= \phi_t+\operatorname{div}_{G_\delta}(\phi\mathbf u)-M L_\delta\mu,\\
r_\mu &= \mu-A(\phi^3-\phi)+\kappa L_\delta\phi .
\end{aligned}
$$

The momentum rows use the corrected gradients for advection, pressure and capillary forcing, and the corrected Laplacian for viscosity. Boundary-target stencils evaluate the explicit phase and chemical normal derivatives and outlet traction. The nine MSE terms consist of four interior rows, two wall rows and three outlet rows. The phase transport divisor is 0.2. The chemical-potential output amplitude is 4, its relation divisor is 1, and its wall/outlet divisor is 4. The remaining row divisors are 1.

## Field evolution

The frozen 20,000-step Nonlocal PINO was evaluated on **64 held-out channels**, labelled Sample 01–64 in draw order (archived IDs 3–66). The original 24 and the additional 40 use the same checkpoint and evaluation points. Each channel has an independent local mixed FEM solution checked under spatial and temporal refinement. The mean full-trajectory phase relative L² error is **1.7173%** across all 64 channels, with **1.7016%** on the original 24 and **1.7267%** on the additional 40. Each trajectory score pools 3,840 physical points and 13 saved times. The mean spatial error at the final time is **1.9858%**. [Held-out geometry plan](assets/case-coverage/channel-test64.json) · [Independent verification](assets/case-coverage/channel-heldout64-validation.json).

<figure>
  <a href="assets/case-coverage/channel-ranked64.pdf"><img src="assets/case-coverage/channel-ranked64.png" width="2007" height="531" alt="Phase evolution for Samples 05, 39 and 04, ranked best, lower-middle and worst across 64 held-out channels, with independent FEM interface contours."></a>
  <figcaption><strong>Best, middle and worst of 64 phase trajectories.</strong> Samples 05, 39 and 04 rank first, 32nd and 64th by full-trajectory phase error (0.9158%, 1.6123% and 2.8305%). Columns show t = 0, 1.5, 3, 4.5 and 6. Color gives the PINO phase, dashed white curves trace the FEM zero-phase interfaces and each panel reports the error at that time. <a href="assets/case-coverage/channel-ranked64.pdf">Editable PDF</a> · <a href="assets/case-coverage/channel-ranked64.csv">All 64 trajectories, ranks and frame errors (CSV)</a> · <a href="assets/case-coverage/channel-ranked64.json">Ranking and reproduction</a>.</figcaption>
</figure>

<figure>
  <a href="assets/case-coverage/channel-midpass24-fem-overlay.pdf"><img src="assets/case-coverage/channel-midpass24-fem-overlay.png" width="2007" height="1240" alt="Mid-passage PINO phase fields and FEM interface contours for Samples 01–24 of the 64 held-out channels."></a>
  <figcaption><strong>Mid-channel passage at t = 4, Samples 01–24 of 64.</strong> These panels show the first 24 draws on a common phase scale. Color gives the PINO prediction and the white line traces the FEM interface. The three earlier FEM controls determined the display time before the 64 held-out trajectories were scored. The mean phase error at this time is 2.2281% for the 24 shown and 2.2252% for all 64 (full-cohort range 0.9976%–3.5109%). <a href="assets/case-coverage/channel-midpass24-fem-overlay.pdf">Editable PDF</a> · <a href="assets/case-coverage/channel-midpass24-fem-overlay.csv">Displayed sample measurements (CSV)</a> · <a href="assets/case-coverage/channel-midpass24-fem-overlay.json">FEM contour coordinates and sources</a> · <a href="assets/case-coverage/channel-midpass24-fem-overlay-validation.json">Contour verification</a>.</figcaption>
</figure>

## Held-out phase error distribution

<figure>
  <a href="assets/case-coverage/phase-error-violins.pdf"><img src="assets/case-coverage/phase-error-violins.png" width="1771" height="885" alt="Full-trajectory phase error distributions for five cases with 64 samples each, including the 64 independent FEM-paired channel geometries."></a>
  <figcaption>The two-phase channel violin uses one full-trajectory phase error per held-out geometry. Across 64 channels the median is 1.6175% and the middle half spans 1.4327%–1.8640%. The vertical axis shows the error ratio on a log scale (0.01 = 1%). <a href="assets/case-coverage/phase-error-violins.pdf">Editable PDF</a> · <a href="assets/case-coverage/phase-error-violins.csv">All 320 observations</a> · <a href="assets/case-coverage/phase-error-violins.json">Distribution statistics</a>.</figcaption>
</figure>

<span id="references-and-comparisons"></span>

## Historical checkpoint comparison on three reserved channels

The 10k and 20k checkpoints below were evaluated on the original reserved geometries, IDs 0–2. The phase error uses all 13 saved times. Velocity, pressure and chemical-potential errors use the 12 positive times. [Historical field gallery](assets/channel_nsch2d.pdf) · [Original phase error histories (CSV)](assets/case-coverage/channel_nsch2d_phase_errors.csv).

| Mean relative \(L^2\) against local FEM | Historical 10k | Selected 20k |
| --- | ---: | ---: |
| Phase, pooled | 1.8396% | 1.6435% |
| Phase, terminal | 2.2708% | 2.1961% |
| Minority phase | 4.8474% | 4.3306% |
| Velocity | 2.0160% | 1.5172% |
| Pressure | 5.4118% | 5.2840% |
| Chemical potential | 15.9168% | 13.9541% |

The budget, learning-rate schedule and number of time samples changed together. Mean improvements coexist with worse errors on some individual cases. The selected run's worst reserved pressure error is 6.5885%, and the between-geometry pressure response is harder to predict than the total field.

<span id="fem-pino-comparison"></span>

## Three-method comparison

The three PINOs share the same width-192 network, hard constraints, time JVP,
20,000-update SOAP schedule and rolling training geometries. We evaluate their
frozen final weights on the **same 64 held-out channels** (Samples 01–64,
draw IDs 3–66) against an independent mixed FEM time integration for each channel.

The nonlocal model uses moment-corrected spatial operators. Local AD samples
2,048 interior queries per geometry and uses all 192 independent boundary
queries. FEM PINO uses four weak residuals with mass-diagonal weighting, natural
phase and chemical fluxes, and natural outlet traction. Its mesh has 15,633
neural nodes with quadratic interpolation for phase, chemical potential and
velocity and linear interpolation for pressure.

<figure>
  <a href="assets/channel_nsch2d_three_method_convergence.png"><img src="assets/channel_nsch2d_three_method_convergence.png" width="2007" height="708" alt="Nonlocal, local AD and FEM PINO relative-L2 convergence through 20000 updates for phase, velocity, pressure and chemical potential"></a>
  <figcaption>All 41 actual evaluations, every 500 updates, on one common development geometry. Thin solid lines: raw errors; thick solid lines: local-linear LOWESS in log10-error (span 0.22). Shading: approximate pointwise 95% fitted-trend confidence intervals from 2,000 circular-block residual bootstrap replicates, block length four. This assumes a smooth trend with approximately stationary short-memory log residuals; it does not measure cross-seed or test-cohort uncertainty or account for unknown smoothing bias. <a href="assets/channel_nsch2d_three_method_convergence.pdf">Editable PDF</a>.</figcaption>
</figure>

<figure>
  <a href="assets/channel_nsch2d_three_method_distribution64.pdf"><img src="assets/channel_nsch2d_three_method_distribution64.png" width="2007" height="708" alt="Paired error distributions for Nonlocal, Local AD and FEM PINO on 64 held-out channels, shown separately for phase, velocity, pressure and chemical potential."></a>
  <figcaption>Each violin summarizes 64 geometries for one method and field at 20,000 updates. Dashed lines show the median and quartiles. Smoothed violin tails extend beyond the observed range. The log axis gives relative error as a ratio (0.01 = 1%). <a href="assets/channel_nsch2d_three_method_distribution64.pdf">Editable PDF</a> · <a href="assets/channel_nsch2d_three_method_distribution64.csv">All 768 field errors (CSV)</a> · <a href="assets/channel_three_method64.json">Evaluation record</a> · <a href="assets/channel_three_method64_validation.json">Independent verification</a>.</figcaption>
</figure>

All three networks predict their fields directly at the same 3,840 physical
points. Each point has equal weight in the space-time relative L² norm. Phase
uses all 13 saved times. Velocity (both components in one norm), pressure and
chemical potential use the 12 positive times. Table entries are arithmetic
means of the 64 geometry-level errors.

| Mean relative L² across 64 channels | Nonlocal PINO | Local AD PINO | FEM PINO |
|---|---:|---:|---:|
| Phase | 1.7173% | 2.1572% | 4.7792% |
| Velocity | 1.5754% | 2.1531% | 4.5227% |
| Pressure | 7.5439% | 12.6387% | 11.5487% |
| Chemical potential | 16.3999% | 18.4433% | 45.8401% |

Nonlocal PINO has the lowest mean error in all four fields for this training seed.
It has the lowest phase error on **53 of 64** channels and the lowest velocity
error on **all 64**. Local AD has the lowest phase error on the other 11.

The FEM chemical potential changes by a mean of 12.54% under time refinement (range 11.54–13.10%) and 2.43% under mesh refinement (2.21–2.68%). The time sensitivity is comparable to some model errors in this field, which limits how finely the chemical-potential scores can distinguish the models.

[Historical three-method distribution on IDs 0–2](assets/channel_nsch2d_three_method_distribution.pdf).

| Same-card warm resource probe | Nonlocal PINO | Local AD PINO | FEM PINO |
|---|---:|---:|---:|
| PDE queries per geometry | 15,633 | 2,048 sampled interior | 15,633 |
| Time block / total times | 18 / 36 | 9 / 36 | 18 / 36 |
| Inclusive time per update | 1.6016 s | 1.7372 s | 1.4169 s |
| Active memory peak | 83.38 GiB | 26.19 GiB | 80.82 GiB |

All use B8 on the same RTX PRO6000 device for these short probes, including batch
preparation. The FEM probe is from the earlier same-device control; the other two
are later paired probes. Parent timers from before process creation through
exit give full cold20k costs of 10.156 h for AD and 8.032 h for FEM, including
initialization, compilation, in-training evaluation, final writes and teardown.
Historical Nonlocal has an approximate external interval of 9.179 h on another
physical GPU of the same model: its UTC timestamp starts immediately after
spawn and exit is observed by ten-second polling plus monitor work. It is not
a strict sub-second or same-device comparison; the earlier 9.163 h value was
trainer-internal. [Complete timing protocol](training.html#cold-training-wall-clock-cost).
Sampled AD uses much less active memory, but its measured update is not faster.

Initial model/optimizer states and all20k condition/time/geometry draws match;
independent saved-field norms and source checks pass. AD retains the nine
pointwise terms and estimates the same full spatial objective by uniform
interior sampling, with explicit independent boundary losses. FEM uses different
weak-loss norms and natural boundary enforcement; its interpolated velocity is
only approximately divergence-free. The nonlocal default remains unchanged.
[Full formulation and validation](https://github.com/NanxiiChen/nonlocal-pino/blob/main/examples/channel_nsch2d/README.md#full-coordinate-fem-weak-residual-control).

## Implementation and reproduction

| Component | Selected setting |
| --- | --- |
| Network | Width 192, four heads, two spatial cross-attention blocks, three time-FiLM layers |
| Derivatives | \(192\times80\) subdivisions, 15,633 nodes, horizon 0.075, capacity 128, cubic moment reproduction |
| Samples per update | 8 geometry draws, 36 stratified times accumulated as two 18-time blocks |
| Online pool | 16 slots, two CPU workers, replace two slots every 50 updates |
| Optimizer | SOAP, 20,000 cold updates, \(10^{-3}\) to \(10^{-5}\), ordinary FP32 |

The 20,000-update nonlocal run on the 96 GB RTX PRO 6000 used 83.50 GiB
of peak active memory. The trainer recorded 9.16 h internally. External
process timestamps give approximately 9.18 h including startup and teardown.
[Timing record](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_training_wall_costs.json).

~~~bash
source .venv/bin/activate
XLA_PYTHON_CLIENT_MEM_FRACTION=0.97 python -m examples.channel_nsch2d.train
~~~

The default loads the prepared random-wall evaluation bank by its configured path. For reference preparation, match the saved wall coefficients and physical parameters, and verify FEM space/time refinement before training. See the [example and configuration guide](https://github.com/NanxiiChen/nonlocal-pino/blob/main/examples/channel_nsch2d/README.md).
