The report uses a physics-only objective over a family of conditions. Initial and boundary data enter through exact output constraints or through explicit loss terms, depending on the case.

## Objective and constraints

Each residual uses the norm, scales and quadrature of its own recipe. A schematic objective is

$$
\mathcal L(\theta)
=\mathbb E_{a,t,\mathbf x}\!\left[
  \sum_{\ell}\lambda_\ell
  \,\ell_\ell\!\left(P_\ell r_\ell(\theta;a,\mathbf x,t)\right)
\right]+\mathcal L_{\mathrm{soft\ data}}.
$$

Here \(P_\ell\) denotes a case-specific residual scaling or transform. Soft-data terms constrain prescribed initial or boundary values. Hard lifts embed such values in the output and omit the matching loss term. Spinodal additionally projects onto a fixed physical-volume mean. Melting hard-imposes only the initial profile in its latent output and learns the subsequent interface motion.

## Sampling and reuse

- **Shared time queries.** Prepare spatial query features once per condition, then evaluate a fresh batch of times. Time JVP differentiates in physical or nondimensional time as specified by the model.
- **Core+halo.** Evaluate residuals on sampled core nodes and retain the full neighbors needed by those rows. Halo values support the stencil. Fixed padding preserves JIT shapes.
- **Rolling spatial pools.** Electropolish starts from 32 complete core+halo sets and replaces them using one background CPU worker. Paired runs at two seeds improve phase and concentration errors at about 4–5% more warm step time on the measured RTX 4090. The selected Melting recipe also rolls 256-core sets and trains for 10,000 updates. The paired fixed control gives lower pooled and terminal phase error against FD at 10,000 updates. The five saved late checkpoints favor rolling three times and fixed twice on pooled FD error.
- **Online inputs.** Fixed-domain cases draw fresh initial fields. Geometry cases roll a bounded pool of meshes, quadrature, known inputs and precomputed operators. Workers prepare these inputs independently of evolved reference fields.
- **Channel batches.** Each update uses eight geometries and 36 times. The natural-flux run splits the geometries across two GPUs, evaluates all 36 times on each and combines the gradients for one optimizer update. The earlier single-GPU explicit-Neumann control used two blocks of 18 times.

## Balancing and preconditioning

Electropolish and particle corrosion use **stopped inverse gradient-norm balancing**. A typical refresh forms weights proportional to the mean gradient norm divided by the term's clipped parameter-gradient norm, then smooths and caps them as configured. This keeps the weights outside the gradient of the weighted objective. Channel NS–CH uses fixed normalizers. Its regional scalar operator supplies wall closure directly, leaving four PDE terms and the outlet traction term in the loss.

Melting optimizes a residual scaled by the Jacobian of \(\phi=\tanh u\). The stable edge formula avoids division by the numerically saturated value of \(1-\phi^2\). Spinodal instead applies a frozen stable-part resolvent to its eliminated phase equation. Their objectives emphasize different residual components and magnitudes, so compare physical residuals or field errors when comparing recipes.

**Causal weighting** is available in research controls. For time-ordered loss segments \(\ell_k\), stopped weights reduce the influence of later times until earlier residuals improve.

$$
w_0=1,\qquad w_k=\exp\!\left(-\epsilon_c\sum_{i<k}\ell_i\right).
$$

The default recipes disable causal weighting. The optimized Ceramic FiLM and joint-query comparison enables adaptive causal weighting in both runs. See the [shared controller](https://github.com/NanxiiChen/nonlocal-pino/blob/main/src/nonlocal_pinn/training/causal.py) for its adaptation rule.

## Validation protocol

The case tables report means of per-condition relative errors. A representative pooled metric for one sample is

$$
e_{\mathrm{pool}}
=\left[
\frac{\sum_{k,i}\tau_k m_i\,\lvert\widehat u_{ki}-u^{\mathrm{ref}}_{ki}\rvert^2}
     {\sum_{k,i}\tau_k m_i\,\lvert u^{\mathrm{ref}}_{ki}\rvert^2}
\right]^{1/2}.
$$

Here \(\tau_k\) and \(m_i\) denote the evaluation time and spatial weights. The terminal metric restricts the sums to the final snapshot. The precise weights, masks and saved times belong to each case. Read interface or minority-phase metrics alongside whole-field \(L^2\) when the bulk dominates.

Direct nonlocal integration holds the spatial model fixed and checks temporal refinement. Independent local FD or FEM tests a different discretization of the local PDE. Their mismatch can be measured on common samples but cannot be removed by subtracting reported relative error magnitudes. Report compilation and first-update cost separately from warmed updates, and distinguish active memory from allocator reservation.

## Current Spinodal online schedule

The Spinodal model starts from random weights and a fresh SOAP optimizer.
It takes 20,000 coarse-graph updates and 14,000 fine-graph updates with JVP
time derivatives. A pool of 1,024 training geometries rolls throughout.
The graph switch preserves weights, optimizer state and active geometries.
Training took 5 h 58 min on a 48 GiB RTX 3090. Two fixed geometries tracked
training progress, and 34 fixed geometries with direct nonlocal references
served for checkpoint selection. On 64 new geometries reserved for independent
FEM acceptance, mean phase error was 4.6871% and 20 cases exceeded 5%.
[Full result and replay settings](spinodal.html#current-online-training).

## Cold training wall-clock cost

Primary training cost covers the complete cold process: imports/device and model
initialization, in-process input/operator preparation, compilation, all updates
and rolling-pool waits, in-training evaluation, final output/checkpoint writing,
and teardown. Use the parent's timer from before process creation through exit;
warm-update measurements are auxiliary and must not replace this total.
Separately prepared input/reference banks, qualification probes, and separately
launched post-training evaluations/audits/plots are outside this interval.

| Example | Updates | Nonlocal | Local AD | FEM PINO |
|---|---:|---:|---:|---:|
| Electropolish | 10,000 | 15.63 min | 18.27 min | 15.44 min |
| Melting 3D | 10,000 | 6.89 min | 10.37 min | 7.35 min |
| Ceramic corrosion | 20,000 | 26.81 min | 28.47 min | 21.01 min |
| Two-phase flow | 20,000 | 4.76 h (2 × RTX 6000D) | 10.16 h (1 × RTX PRO 6000) | 8.03 h (1 × RTX PRO 6000) |
| Spinodal (historical graph) | 50,000 | 2.2464 h | Omitted after resource probes | 1.9035 h |

The channel's natural-flux run used two GPUs, so its elapsed time compares different hardware configurations. The previous explicit-Neumann control took approximately 9.18 h on one RTX PRO 6000, reconstructed from external timestamps with ten-second exit polling. The other table values use recorded pre-launch/post-exit parent timers. Ceramic's three controls share an earlier physical RTX PRO 6000. Electropolish, Melting, the channel AD and FEM PINOs, and the historical Spinodal controls used the same later RTX PRO 6000. Each total includes its declared monitoring workload. [Channel training and hardware record](assets/channel-natural64/channel_natural_neumann20k.json).

The optimized time-JVP architecture comparisons measure complete cold wall time. Both ceramic architectures use adaptive causal weighting.

| Example | Spatial attention + decoder FiLM | Joint space-time query |
|---|---:|---:|
| Electropolish | 20.67 min | 34.20 min |
| Ceramic-particle corrosion | 47.60 min | 170.14 min |
| Melting 3D (separate 10k study) | 6.89 min | 14.99 min |

[Spatial-method clocks](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_training_wall_costs.json) · [Optimized Electropolish and Ceramic measurements](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_core_jvp_fusion_figures.json) · [Melting temporal measurements](https://github.com/NanxiiChen/nonlocal-pino/blob/main/artifacts/pino_time_fusion_wall_clock.json).
