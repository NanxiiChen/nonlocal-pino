# Spinodal online experiment review and next steps

## Goal and acceptance

Review the original direct-solver experiment and subsequent training/acceptance
against the user's preference to use online rolling geometry across examples.
State completed evidence, remaining gaps and a short prioritized experiment
roadmap. This is a planning/review task; do not start more training or solvers.

## Review outcome

The original practical direct-solver objective is complete: the requested
fixed-horizon mesh control, matched-mesh horizon reduction, small-horizon
mesh check, optional0.04 horizon, time accuracy, wall diagnostics and six
reserved-geometry acceptance were performed. The original eight-case mean
31.96% becomes8.93% with0.04/0.014. Subsequent calibrated Cartesian
0.016/0.012 direct references give2.07% on the six known FEM cases; the
0.008/0.005 direct check gives1.32% there. Keep their different cohorts
explicit. The fixed0.016-horizon refinement increases the FEM gap from2.07%
to2.93%, so the compact pair is an empirically calibrated spatial graph,
not evidence of full finite-horizon resolution or a proved local-limit
convergence result. Near-wall truncation was diagnosed; a newly derived
boundary correction has not been implemented/qualified.

The requested continuous-time JVP, pure nonlocal residual, overall cold
start, rolling geometry and coarse-to-fine training are also complete in
the research route, including restart/geometry/optimizer provenance. The
fresh64 FEM acceptance is complete, with sample mean4.69%,P95 9.04%,
worst11.96%,44/64below5%. Population-mean<5% and all-case<5% remain
unestablished. The old fixed-pool control is retained as historical
evidence; superiority over it is not a prerequisite for the user's shared
online workflow direction.

## Proposed next work, in priority order

1. **Cheap error decomposition on the existing64 geometry benchmark.**
   Solve the frozen fine nonlocal graph directly on all64, reusing the
   qualified FEM fields and current-model predictions. Compare direct
   nonlocal–FEM, PINO–direct nonlocal and PINO–FEM at common points/times,
   including bulk, fixed-width walls and hole-wall regions. These norms
   are separate measurements, not additive error components. At present
   no native direct trajectories exist for these64; the old six-case2.07%
   gap must not be assumed to cover their tails. This is the most useful
   next numerical experiment before spending another training budget.
2. **Formalize the already tested online route.** The production rolling
   controller and builder hook already exist, but compact inputs, sparse
   metric-cache replacement and the two-stage schedule are orchestrated
   by `docs/tasks/spinodal_jvp_train.py` and report launchers. Make these
   an explicit optional configuration of the formal example training
   entry, preserving JVP and input-only rolling construction. Check field,
   residual/gradient, draw/refresh and restart parity with the frozen
   research route. This is engineering closure and focused qualification,
   not another wide parameter search. Global production defaults and
   unrelated examples are not changed by this planning session.
3. **Choose one all-online numerical control based on step1.** If model
   fitting dominates, compare width384 rolling fine-only cold training
   with rolling coarse-to-fine cold training under the same device and
   declared5–8hour wall budget. Keep physical settings, JVP, network,
   sampling rules and optimizer policy fixed; report actual update counts
   and LR histories, since equal wall time is a cost comparison rather
   than an equal-update ablation. This missing control tests whether coarse
   warmup is worth retaining. If direct-operator error dominates the hard
   cases, first run small direct joint horizon/grid refinements and wall
   diagnostics; qualify symmetry, constants and weighted conservation
   before any boundary change or full retraining. Do not guess a closure.
4. **Freeze the chosen configuration, then validate reproducibility and a
   new untouched FEM cohort.** Add independent training seeds once the main
   online recipe is fixed. The current64 may be used for error diagnosis;
   future configurations adjusted using those results need new final
   acceptance geometries. Keep a fixed native validation cohort separate
   from both online gradient inputs and final FEM acceptance. Do not
   roll the validation/test cohorts along with the training geometry pool.

The user's immediate consistency goal can proceed through step2 with the
current bounded-accuracy candidate. Further tail-accuracy work is conditional
on the diagnostic result rather than an unbounded continuation. No new
training, direct solve or default promotion was authorized/launched here.

## Historical state and context

Active on 2026-11-29 Asia/Hong Kong. No competing active task exists.
The original direct study, continuous-time JVP spatial controls, fixed-pool
cold control, rolling cold curriculum and fresh64 FEM evaluation are archived.
Current online model: width384, seed42, fresh SOAP,20k coarse0.032/0.024 then
14k fine0.016/0.012,1024slots/32replacements every100updates, pure nonlocal
JVP residual. It took5h58min. New64-case FEM mean4.6871%,P95 9.0438%,worst
11.9636%,44/64below5%. Historical fixed-pool mean on the same64is5.0250%.
Its paired advantage is uncertain; online remains the user's common workflow
preference rather than a requirement to outperform a fixed pool.

No blocker. Review and preference recording are complete. No job is queued.

## /task-end

Planning/review complete. Numerical evidence and actual code entry points
were checked. Changed memory files are `docs/DECISIONS.md`,
`docs/PROGRESS.md` and this archived roadmap. Only documentation changed;
inspect the diff and run `git diff --check`, with no code tests or numerical
reruns required. The next experiment remains a proposal, not an active job.
