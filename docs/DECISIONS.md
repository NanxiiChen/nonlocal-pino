# Decisions

## 2026-10-24 — Independent research project with preserved recovery baseline

Decision: user approves splitting nonlocal and fracture research; create
independent packages from nonlocal-KKS dev61352f1 while preserving the source
checkout, environment, all external artifacts and a verified history/worktree
backup. Reason: separate research responsibilities without losing validated
numerics or historical continuation. Rejected: in-place deletion, immediate
artifact relocation, third common runtime package and history rewriting.
Relation: approved proposal and docs/migration/source-map.json.

Numerical bodies and explicit config values are preserved; imports/package
ownership and complete source-snapshot collection change. Old run identities
are not rewritten or bypassed. Original mixed decisions remain in Git history
and /root/nonlocal-KKS/docs/DECISIONS.md, rather than being selectively edited
into a false new history.

## 2026-10-24 — Validate split and close migration without new simulations

Decision: accept code organization after owned regression suites, exact
configuration/fixed-input comparison, isolated imports, artifact checks and
verified bundle recovery. FEniCS checks run in its separate environment; GPU
training/performance is outside migration scope. Record historical resume
limitations instead of weakening identity guards. Network timeouts justified
independent copies of exact baseline dependency payloads, followed by standard
PEP660 project installation and frozen/offline lock audits. Switch only the
package index to official PyPI; keep all53 source dependency versions and
make the already-used Gmsh4.15.2 an explicit optional mesh extra. Rejected:
version upgrades, shared-source path injection and declaring old checkpoints
transparently compatible without validation. Relation: migration/VALIDATION.md.

## 2026-10-24 — Publish the validated split as a private repository

User requests a private GitHub repository for each split project. Prepare the
validated split commit on dev and a regular merge into main; push only main
after CLI browser authentication. Retain original code/history/data/backup and
all existing numerical validations. No default or numerical changes. Repository:
https://github.com/NanxiiChen/nonlocal-pinn
Reason: private remote backup and independent project development. Rejected:
empty repositories, pushing dev or changing the original project's remote.
Relation: completed split; publication coordinator record in the source project.

## 2026-10-24 — Confirm private GitHub publication

Created NanxiiChen/nonlocal-pinn as private under the authenticated NanxiiChen
account. Configured only this project's origin and host-scoped local credential
helper; published main after a regular dev merge. Verified private visibility,
main default branch, only main remote branch and local/remote SHA equality.
Reason: user requested private repositories after approving the split and
completed browser authorization. Rejected: pushing dev, modifying original
source origin, or relaxing privacy before publication. No numerical changes
or repeated expensive tests; existing validations remain valid.

## 2026-10-24 — Diagnose melting against the implemented IVP before tuning

Decision: audit the claimed analytic profile by substitution, evaluate existing
checkpoints read-only, and compare a converged independent radial local control
before proposing training or physical changes. User confirms reference means the
analytic profile and checkpoints are under the existing melting log root.
Reason: spherical curvature makes the linear-radius profile inexact, while its
magnitude must be separated from optimisation and strong forcing sensitivity.
Rejected: calling every discrepancy a PINN failure, treating the analytic profile
as exact, silently changing the PDE/BCs or resuming historical checkpoints.
Relation: docs/tasks/icemelting-late-time-diagnosis.md.

## 2026-10-24 — Separate melting reference bias from unstable-phase PINN error

Decision: retain the declared PDE and report the linear-radius tanh profile as an
inexact comparison, with independently checked local/discrete controls. Default
N1=4e-5, N2=0.079012345679, N3=6.285393611 imply fprime(+1)=12.41276253:
small ice-phase errors grow strongly. Refined radial control gives R(1)=0.14947178;
SOTA gives 0.14619212 and a widened interface with inward speed 0.24005.
Six-neighbour cubic quadrature has second-moment coefficient 0.68585478, but its
float64 direct evolution stays near R=0.1502; local AD shows similar PINN bias.
Reason: quantify distinct reference, quadrature and approximation errors instead
of attributing visible acceleration to curvature alone. Rejected: arbitrary
mobility/source changes, claiming all checkpoints disappear within training,
or enabling causal weighting without checking its core-mask normalisation.
Relation: icemelting-late-time-diagnosis; diagnosis only, no physical/API changes.

Historical evaluation requires numerical semantics as well as checkpoint leaf
shapes: pre-2026-07-16 train.py used getattr(jnp, activation) with tanh fallback,
so gelu-labelled baseline2/local_ad checkpoints used tanh (a555329 source).
Read-only reconstruction records this explicitly; config/identity guards and
external artifacts remain unchanged. Graph-conv experiment configs cannot be
reconstructed with the present Fourier-only builder and are excluded.

Provenance clarification: the fallback statement refers to the early July15
implementation a555329 and the specifically replay-validated baseline2/local_ad
runs, not every run before July16; later July15 source 29d8c26 already passes
activation strings to the registry. Completed diagnosis and durable evidence
are archived at docs/tasks/archive/icemelting-late-time-diagnosis.md.

## 2026-10-24 — Explore stable latent phase representation without changing PDE

Decision: retain the original six-neighbour cubic graph and compare isolated
5 s pilots using raw phase, a hard-IC tanh latent distance, and its analytically
transformed residual; consider an expanding-time-horizon pilot. Use direct
float64 integration of the same graph for validation, including physical 4 s.
Reason: tanh latent values represent exponentially small bulk phase deficits
without asking a raw network to resolve 1 minus tiny numbers; exact initial
geometry removes soft-IC ambiguity. Record the linear front motion in the
trial function as a deliberate physics prior, and compare its untrained error
so training gains are not confused with that prior. No Eikonal penalty or
reference labels enter training. Rejected: changing forcing/mobility, arbitrary
residual clipping/division by a numerical floor, using analytic targets for
training, altering delta during optimisation, and overwriting historical runs.
Relation: docs/tasks/icemelting-late-time-accuracy.md. This is a bounded research
pilot, not acceptance of a production default or a general-geometry claim.

## 2026-10-24 — Preserve latent dynamics rather than only bounding the phase

Decision: prioritize the exactly transformed nonlocal residual in the hard-IC
tanh pilot. For phi=tanh(u), the residual is
u_t + N1*sum_j w_ij*sinh(u_i-u_j)*cosh(u_i)/cosh(u_j) - N2*tanh(u_i) + N3.
Evaluate the cosh ratio using logaddexp, without division by rounded 1-phi^2.
Pointwise residual zeros agree analytically; its MAE is a different optimisation
objective, explicitly emphasizing bulk latent evolution. No arbitrary floor or
residual clipping is introduced. The trial function subtracts the known constant
latent forcing N3*t and embeds the given initial signed distance exactly.
Reason: the first 5 s pilot gives relative L2=6.31e-5 and radius error -0.0252%;
tanh/hard-IC with original phase residual gives 5.47e-4 and +0.235%, worse than
the untrained prior's 4.25e-4 field error. Expanding-horizon pilot gives 7.99e-5,
so it has no demonstrated additional benefit here. Rejected: treating output
bounding alone as a cure or attributing the initial prior's accuracy to learning.
Relation: icemelting-late-time-accuracy. Seed repetitions are pending; unchanged
six-neighbour discretisation error is outside these accuracy claims.

## 2026-10-24 — Close five-second accuracy exploration with replicated evidence

Decision: recommend opt-in production integration of hard-IC latent values and
the exact transformed nonlocal residual. Eight isolated 2000-step pilots retain
the same physical equation and six-neighbour graph. Seeds 42/7/123 give 5 s
full-grid relative L2=6.31e-5–1.02e-4 and worst six-direction radius error 0.0563%;
original-phase latent controls give 4.36e-4–5.47e-4. The untrained prior is 4.25e-4,
so bounding alone did not improve its terminal field accuracy. Direct float64
dt-halving error is 3.46e-9. Reason: replicated geometry/field checks support the
transformed objective, while single-seed curriculum has no extra benefit here.
Rejected: claiming continuous-PDE convergence from a fixed graph, relying on
volume-averaged residual alone, crediting the prior to learning, or changing
production defaults before a matched integration/full-budget validation.
Relation: archived docs/tasks/archive/icemelting-late-time-accuracy.md and JSON
with configuration/source/checkpoint provenance. No historical run was resumed;
new generated artifacts remain in distinct local reports/ directories.

## 2026-10-24 — Suspend strong-prior recommendation and test learned evolution

Decision: accept the user's objection to embedding -lambda*t in the trial
function. Earlier pilots demonstrate correction of a strong motion prior,
not autonomous PINN discovery of melting evolution. Suspend the production
recommendation until controls with u=u0+t*N and no explicit forcing/motion term
are tested. Retain the exact initial condition, which is prescribed problem
data, and derive both objectives from the unchanged nonlocal PDE. Compare at
matched budget and evaluate only against the already verified graph reference.
Reason: separate conditioning improvements from knowledge of the target motion.
Rejected: defending low errors as general solver evidence, hiding the prior,
or replacing it with a prescribed radius/velocity/width penalty.
Relation: docs/tasks/icemelting-weak-prior.md; earlier records remain preserved.

## 2026-10-24 — Initial-condition-only control learns motion from the PDE

Decision: keep speed-free controls as the default research experiment. The trial
function u=u0+t*N is independent of lambda at fixed network weights; its zero
network remains stationary (5 s untrained relative L2=0.7718035). The exact IC
is prescribed data, not future motion. Seed42 at 2000 steps gives phase-residual
L2=0.00466244 and transformed-residual L2=8.829e-5 at 5 s, with no reference labels
in training. Reason: this directly tests evolution learning rather than only
correcting a near-reference trajectory. Additional seeds are pending. Rejected:
crediting earlier prior accuracy to the network, fixing an evolved radius or
width, and assuming one seed proves broad generalisation.
Relation: docs/tasks/icemelting-weak-prior.md. The older strong-prior controls
remain explicit and their artifacts are untouched.

## 2026-10-24 — Close speed-free controls and narrow the recommendation

Decision: prefer IC-only trial functions for any subsequent integration; keep
strong-motion methods only as explicit historical controls. Seven 2000-step runs
retain all other physics/graph/architecture/optimizer/sample settings. Three
paired seeds give transformed 5 s L2=8.66e-5–1.53e-4 versus phase-residual
0.003804–0.004662 (28.5–52.8x paired reduction), starting from a stationary field
with L2=0.7718. Worst six-direction radius error is 0.0724% vs 3.0894%.
Reason: gains survive removal of near-reference motion, addressing the user's
methodological objection. Rejected: reinstating the nominal speed, extrapolating
to general PDE performance, or confusing fixed-graph and continuous-PDE error.
Relation: docs/tasks/archive/icemelting-weak-prior.md plus durable JSON/figure.
Changed only the isolated research runner's default; production training and
historical artifacts remain untouched. Production integration remains opt-in
follow-up work, with matched full-budget and spatial validation still needed.

## 2026-10-24 — Disambiguate the original baseline and terminal metric

Decision: audit the historical no-hard-IC checkpoints separately from the new
hard-IC phase-residual controls. Compare at physical 4 s and label analytic versus
same-graph references explicitly. Reason: the user correctly noted that the new
0.0038–0.0047 terminal errors cannot describe the original production model.
Rejected: relabelling the hard-IC control as the historical baseline, treating
the logged pooled-time metric as terminal-only, or asserting a matched ablation
across different historical budgets. Relation: icemelting-baseline-metric-audit.

## 2026-10-24 — Integrate the IC-only latent formulation by explicit request

Decision: default production melting to the IC-only tanh representation and
stable exact transformed residual, with explicit formulation selection retaining
raw-phase/soft-IC and hard-IC/phase controls. Keep the legacy raw network builder
unchanged for read-only historical reconstruction; new production wrapping is
explicit. Train a fresh run and label analytic and graph-reference L2 separately.
Reason: the user now explicitly authorizes production integration and cold start
after reviewing the numerical controls. Rejected: resuming historical weights,
building in nominal motion, silently dividing by saturated sech squared, and
presenting analytic discrepancy as numerical solver error.
Relation: icemelting-production-latent; archived weak-prior and metric audits.

## 2026-10-24 — Monitor a bounded production cold start before full-budget use

Decision: preserve the base 4 s/20000-update sampling and optimizer budget, and
provide a separate 2000-update production cold-start preset with the validated
K_core256/Nt16/lr0.001 settings. Evaluate every200 updates, full-grid terminal
errors every1000 and at initialization/finalization, against separately labelled
analytic and verified graph targets. Match the existing 5 s reference at physical
0/1/2/3/4 s after checking common dimensional parameters and spatial identity.
Reason: validate the actual production entry point with a reviewable L2 history
without misrepresenting the bounded run as a full-budget validation. Rejected:
silently changing the full training budget, interpolating or relabelling reference
snapshots, dropping the original pooled metric, redundant IC GradNorm terms, and
masking numerical failure with nan_to_num. Relation: icemelting-production-latent.

## 2026-10-24 — Close production integration with two fresh measured histories

Decision: retain ic_latent as production default and keep base sampling/lr/budget
otherwise unchanged. Two2000-update GPU cold starts at4 s complete: base
K_core2000/Nt64/lr0.005 gives full-grid terminal graph L2=3.862e-4 and analytic
L2=0.001397; the separate bounded preset256/16/0.001 gives3.018e-5 and0.001028.
Reason: actual production-entry-point runs, numerical regression checks, and
independent reload/IC/radius checks verify the integration. Both share identical
fresh initial weights and show nonmonotonic late L2. Rejected: reporting only the
better preset as default-batch performance, claiming monotonic convergence,
attributing differences solely to lr when batching also differs, or presenting
2000-update/4 s runs as full20000-update/5 s validation. Relation: archived
icemelting-production-latent task, JSON with exact provenance and L2 figure.

## 2026-10-24 — Promote the best audited melting run by directory tag

Decision: append -sota to 20261024-ic-latent-coldstart-01 and rename the old SOTA
directory to legacy-raw-phase-soft-ic. Preserve run contents and original config/
source/event identities, recording the rename and current artifact locations.
Reason: the user explicitly requests filesystem naming changes; the promoted
run has the lowest terminal full-grid4 s error among the audited production
cold starts against both references. Rejected: promoting the worse default-batch
run, comparing unlike horizons/strong-prior controls for this tag, overwriting a
destination, rewriting checkpoint/config/event bytes, or retaining a SOTA symlink
that duplicates TensorBoard runs. Relation: icemelting-run-tags.

## 2026-10-24 — Prefer explicit artifact paths over file hashes

Decision: remove file-hash creation and verification from melting runtime and
replay Python, record source/model/reference paths, and load config/checkpoint/
NPZ data directly. Reason: the user explicitly does not want hash-based artifact
handling; normal loaders already use paths and do not need these extra manifests.
Keep dimensional/grid/shape/time compatibility checks because they establish
which PDE the reference solves. Rejected: retaining a hidden checksum gate,
introducing a replacement hash scheme, or rewriting historical source/checkpoint
contents merely to erase prior recorded metadata. Static historical reports and
migration/rename evidence remain past records, not loading requirements.
Relation: icemelting-direct-path-loading. This preference applies to future work.

## 2026-10-24 — Describe the current production strategy before research history

Decision: organize the melting README around the current IC-only latent default,
with explicit residual/loss/sampling/optimizer/evaluation and loading semantics.
Separate 4 s production defaults from the 5 s FEM/research configurations, and
link archived run evidence rather than duplicating transient performance tables.
Reason: the user requests a self-contained record of the current case strategy;
the existing README foregrounds pilot history and mixes solver/training defaults.
Rejected: documenting stale parameters, implying tanh output alone is the new
objective, embedding a future-motion prior, or changing code while documenting it.
Relation: icemelting-strategy-readme. No formulation or configuration is changed.

## 2026-10-24 — Set five-second defaults and compare configured optimizers

Decision: change production Tc from4 to5 s (normalized horizon stays0–1) and
compare fresh SOAP/Adam production runs at the full20000-update base budget.
Keep IC-only latent formulation, architecture, seed42, graph, spatial/time
sampling and lr0.005/schedule identical; vary optimizer selection only. Use
the existing direct5 s graph integration strictly for labelled evaluation.
Reason: the user explicitly requests the default horizon change and an empirical
optimizer comparison. Rejected: extrapolating4 s weights, changing both algorithm
and representation/lr unnoticed, selecting different random batches, hashing
artifacts, or claiming a single shared-lr experiment proves globally optimal
performance across optimizers. Relation: icemelting-soap-adam-5s.

## 2026-10-24 — Lower the default and comparison learning rates before launch

Decision: use lr_init=1e-3 in the production base config and both5 s optimizer
runs, preserving the same schedule, sampling and20000-update budget. Reason:
the user explicitly requests1e-3 and the steering arrived before either run
started. This supersedes the0.005 rate in the preceding planned protocol.
Rejected: comparing optimizers at different rates, continuing with the old rate,
or changing the experiment mid-run. Relation: icemelting-soap-adam-5s.

## 2026-10-24 — Respect the reduced five-thousand-update budget

Decision: set base iterations to5000 and compare both optimizers at5000 updates.
Stop the running SOAP process and use its already-saved ckpt_005000.eqx; run
Adam fresh for5000 only. Reason: the user explicitly reduces the budget while
SOAP is running. The later SOAP iterates are preserved as history but excluded
from the paired comparison and timings. Rejected: finishing20000 anyway,
comparing unequal update counts, deleting valid earlier checkpoints, or
overwriting the interrupted run's original saved config. Relation:
icemelting-soap-adam-5s; this supersedes the earlier20000-update plan.

## 2026-10-24 — Close the equal-budget five-second optimizer comparison

Decision: retain SOAP as default with Tc5 s, lr0.001 and5000 updates. Selected
5000-step checkpoints give terminal full-grid graph L2=6.110e-5 for SOAP and
7.395e-4 for Adam; tail sampled medians differ by4.99x. Speeds after compilation
are close (~27–28 ms/update). Reason: direct paired production measurements,
identical initial weights and independent field/geometry checks favor SOAP's
late accuracy/stability under these settings. Adam's lower analytic error is
partly cancellation against that approximate profile (error cosine~-0.973),
not lower fixed-graph solution error. Rejected: presenting12.1x endpoint ratio
as universal, counting interrupted SOAP work beyond5000 in paired timing,
retagging unlike4 s/5 s runs by an unqualified score, or changing the optimizer
default on analytic error alone. Relation: archived icemelting-soap-adam-5s
task with direct paths, JSON evidence and comparison figure.

## 2026-10-24 — Identify the validated five-second SOAP preset as canonical

Decision: explicitly designate train_base.py as the default configuration from
the selected 5 s SOAP ckpt_005000.eqx, recording its direct path in the artifact
index. Retain ic_latent, SOAP, lr0.001, 5000 updates, seed42, K_core2000/Nt64
and the matching network/operator settings, which already match the winner.
Keep the graph-reference path optional and document the explicit monitoring
override; it affects evaluation only. Reason: the user requests the best result
as the default. The saved run's 20000-update plan is historical; the selected
checkpoint and current default budget are5000. Rejected: rewriting that saved
config, automatically loading trained weights for a fresh run, adding a required
local reference artifact, or conflating the old4 s SOTA tag with this5 s default.
Relation: icemelting-default-preset and archived icemelting-soap-adam-5s.

## 2026-10-24 — Frame the latent residual as model-dependent preconditioning

Decision: describe the generalization as an invertible bounded-variable change
combined with inverse-Jacobian residual scaling. Prioritize nonconserved scalar
Allen-Cahn and thermally coupled tests; treat conserved and multiphase models
as separate derivations with conservation/constraint checks. Reason: scalar
chain rules generalize independently of geometry/dimension, and Glasner (JCP,
2001, doi:10.1006/jcph.2001.6933) already studies atanh nonlinear preconditioning
for Allen-Cahn and nonisothermal phase fields. This is relevant precedent, not
cross-model evidence for our PINN loss. Rejected: claiming invention of the
variable change, universal L2 improvement, automatic conservation/energy
stability, or automatic suitability of tanh for fields that reach/cross its
range limits. Keep the validated implementation unchanged. Relation:
icemelting-residual-generalization.

## 2026-10-24 — Separate reaction cancellation from hard ICs in corrosion

Decision: exclude hard initial conditions from this assessment and retain the
existing 0-1 corrosion phase map phi=(1+tanh(z))/2=sigmoid(2z). Its derivative
is2*phi*(1-phi). Both implemented reactions g'=2*phi*(1-phi)*(1-2phi) and
h'=6*phi*(1-phi) cancel analytically; their transformed terms are respectively
N_AC2*(1-2phi) and -3*N_AC1*q*dc0. The nonlocal edge ratio is exactly the same
tanh ratio already used for melting. Reason: direct inspection of both corrosion
loss modules and the shared KKS constraint, plus the equivalent sigmoid/tanh
identity. Rejected: inventing a new -1..1 corrosion model, changing physical
parameters, adding hard ICs to explain this cancellation, or dividing the
concentration equation by the phase Jacobian. Phase-map saturation, graph
ratios, coupled stiffness and exact endpoint BCs still need numerical care.
Relation: corrosion-latent-residual-assessment; this is algebraic suitability,
not a measured corrosion accuracy improvement.

## 2026-10-24 — Align coupled-model references before residual ablation

Decision: use explicit research presets for corrosion2d single-pit and rough
electropolish2d, preserving each case's physical parameters, horizon, geometry,
KKS output map and soft IC/BC treatment. Use a101x51 sparse cubic graph with
delta0.02 for bounded pilots and regenerate references by independent float64
implicit integration of that graph with prescribed Dirichlet nodes and
interior-only evolution. Check tighter integration tolerances before training.
Matched5000-update pairs use SOAP/lr0.001/seed42, K_core256/Nt16, and identical
sample pools. Normalize the latent phase residual as r_phi/[4phi(1-phi)] so
its interface-centre scale matches the original; keep concentration transport.
Reason: old corrosion FEM omits the PINN's solid side/top BCs, both FEM solvers
mislabel the final clamped step's interval, and rough FEM IC lookup differs
from PINN evaluation. Local FEM and nonlocal graphs also differ spatially.
Correct solver discrepancies; use regenerated graph integration as the main
ablation reference, without claiming continuum-PDE convergence. Rejected:
reusing old arrays, changing mobility/time horizon, conflating model mismatch
with optimization, adding hard ICs, denominator floors or overwriting old data.
Relation: coupled-latent-residual-experiments; presets remain experimental.

## 2026-10-24 — Make FEM boundary checks and initial traces explicit

Decision: mark corrosion pit-mouth Dirichlet conditions pointwise on bottom
nodes, retain explicit solid side/top BCs, and apply prescribed BC values to
both FEM solvers' initial vectors. Reason: a small-mesh smoke solve found the
old topological facet predicate could miss a narrow mouth entirely; the PINN
and graph reference define it by position. Also correct the electropolish README
CH local-Laplacian sign to match both implementations (minus N_CH*Laplacian(q)).
These are traceable alignment corrections, not a new constitutive model.
Relation: coupled-latent-residual-experiments; historical files are retained.

## 2026-10-24 — Retain original coupled-model defaults after negative pilots

Decision: do not promote the transformed phase residual for corrosion2d or
electropolish2d. At matched5000 updates/seed42 with soft ICs, terminal phi/c
L2 is0.03484/0.04135 versus0.56839/0.54585 for corrosion, and0.28604/0.29443
versus0.34398/0.37920 for electropolish (original versus transformed). Reason:
fresh same-graph references passed temporal-refinement checks; paired configs
and initial weights match and CPU checkpoint reload reproduces GPU fields.
Corrosion's transformed concentration branch is nearly c_L=0, with85.2% zero
output derivatives on the probe grid/times. Both electropolish arms produce
three vertical interfaces where reference has one, so its better transformed
contour-distance score cannot establish overall accuracy. Rejected: selecting
metrics to claim success, comparing unlike budgets, attributing poor results
to unverified old references, claiming the variable change is mathematically
invalid, or extrapolating one-seed pilots to all hyperparameters/models.
Future studies should isolate coupled-loss balance and concentration saturation
before adding other constraints. Relation: coupled-latent-residual-experiments.

## 2026-10-24 — Audit coupled KKS gradients and inherited residual scales

Decision: interpret the paired pilot as a transfer test with inherited AC/CH
scales, not a tuned comparison of each formulation. Corrosion retains
ac_scale=1e-7/ch_scale=1 (electropolish1/1). Phase-only inverse-Jacobian
preconditioning remains algebraically valid under c=c_L+dc*h(phi), but the
concentration tanh Jacobian and cross-coupling are not removed. Do not apply
the phase divisor to CH or automatically invert the full coupled Jacobian.
Reason: AD verifies the triangular joint Jacobian. On the same original-final
corrosion checkpoint and first deterministic training batch, switching only
the residual raises scaled AC parameter-gradient L1 norm1996.32->25203.83;
other terms are identical. On the transformed-final checkpoint the recomputed
GradNorm proposal caps CH and both BC weights; solid BC gradient is3.92e-11
despite loss0.00127194. Removing pre_scale would push the AC gradient above
the existing1e6 norm ceiling even at initialization (~1.99e10). These are
checkpoint probes, not reconstructed historical optimizer weights. Rejected:
claiming unchanged pre_scale ensures unchanged loss balance, removing it
without measuring gradients, treating KKS as an algebraic incompatibility,
claiming saturation proves the sole cause, or asserting a retuned L2 gain
without a new controlled experiment. Relation: coupled-latent-residual-experiments.

## 2026-10-24 — Separate concentration output constraints from AC pre-scaling

Decision: add research-only direct concentration c=raw[1] with the phase tanh
retained, and run paired original/latent controls at AC1e-9 for both KKS and
direct-c maps. Keep CH scale1, soft IC/BC, all physical parameters and the
validated graph reference. Reason: the user authorizes removing the output
constraint or changing scale; previous gradient probes motivate testing a
100-fold smaller AC scale. Existing AC1e-7/KKS pairs provide the first scale
control. Rejected: changing the physical KKS free energy, unbounding phase
while still using the tanh-derived residual, clipping concentration outputs,
adding hard IC, removing all scales without a measured reason, or promoting
unvalidated settings. Treat physical-field initialization differences across
maps explicitly and report concentration ranges. Relation:
corrosion-kks-scale-ablation.

## 2026-10-24 — Keep coupled defaults after KKS/scale ablation

Decision: retain bounded-KKS/original-residual defaults; expose direct-c and
positive AC/CH scale overrides only in the research runner. Four new5000-step
controls at AC1e-9 yield terminal phi/c L2 KKS phase0.04212/0.04992, KKS
latent0.43679/0.44957, direct phase0.53846/0.53685 and direct latent
0.53645/0.52965. Reason: no new setting beats prior KKS/AC1e-7 original
0.03484/0.04135. Smaller scaling removes exactly-zero concentration output
derivatives in the KKS latent probe but produces extra phase bands and poor
L2. Direct output has no concentration saturation yet both residuals barely
grow the pit. Independent config/initial-weight/CPU-checkpoint replay passes.
Rejected: declaring fundamental KKS incompatibility, treating zero saturation
as sufficient for accuracy, selecting an earlier transient dip, promoting a
new default from negative controls, or claiming this one-scale/one-seed pilot
exhausts tuning. The physical KKS free energy remains unchanged. Relation:
corrosion-kks-scale-ablation.

## 2026-10-25 — Diagnose latent bulk amplification before further tuning

Decision: explain negative corrosion transfer by measured objective/gradient
redistribution, stiff near-pure-phase dynamics and concentration coupling;
distinguish observations from unique causal proof. At a fixed accurate model,
bulk carries99.47% of transformed AC residual versus8.54% original, despite
2.36e-4 bulk phase MAE. Bulk/interface gradient-norm ratio changes0.030->2.89.
Near uniform solid, original reaction vanishes as epsilon but transformed
reaction tends to-N2/2=-8.8e8. Graph/CH identities, physical-c finite differences
and the pure-phase limit pass. Reason: algebraic cancellation need not improve
coupled optimization; reduced scaling/removing KKS failed to restore L2.
Rejected: claiming loss shares prove optimizer direction, assuming latent
updates always oppose physical error (the probed full gradient does not),
blaming simple FP32 residual roundoff, requiring hard IC in the theory, or
declaring a universal impossibility. Bounded/partial inverse weighting remains
an untested candidate, not a promoted default or demonstrated gain. Relation:
corrosion-latent-mechanism, coupled-latent-residual-experiments and
corrosion-kks-scale-ablation.

## 2026-10-25 — Test bounded inverse phase weights before removing scales

Decision: add explicit research-only bounded residual with eta1/0.1/0.01,
corresponding to spatial weight caps2/11/101. Screen at seed42 with the existing
AC1e-7/CH1 and5000-update/50 s budget, unchanged PDE/reference/KKS/soft IC/BC.
If both terminal physical-field errors improve, validate a second seed and
matched AC=CH=1 controls before any default or scale removal. Reason: the user
authorizes this candidate and conditional removal, while diagnosis separates
spatial bulk amplification from coupled equation scaling. Rejected: silently
regularizing the exact latent residual, changing physical coefficients,
reference-guided training, adding hard IC, selecting transient dips, or assuming
bounded spatial weights remove the need for equation balancing. These eta
values are explicit exploratory hyperparameters, not physically derived optima.
Relation: corrosion-bounded-residual and corrosion-latent-mechanism.

## 2026-10-25 — Replay original control for the bounded experiment

Decision: add a fresh5000-step/seed42 original-residual cold start with all
current pilot settings and a separate explicit run name. Retain the historical
original in the report. Reason: bounded cap2 exhibits late-step fluctuations;
current-runtime replay is a stronger control than comparison only to a saved
historical checkpoint. Rejected: selecting its4400-step dip, changing budgets,
or replacing/deleting prior results. Relation: corrosion-bounded-residual.

## 2026-10-25 — Keep corrosion defaults after bounded and no-scale validation

Decision: retain original residual/KKS/AC1e-7 defaults; keep bounded eta only
as an explicit research option. Eight new5000-step cold starts show eta0.1
(cap11) improves terminal phi/c at seed42 from0.03984/0.04722 to
0.01619/0.01928, but worsens validation seed7 from0.02664/0.03160 to
0.03661/0.04343. Both AC=CH=1 controls have phi L2~0.512, no terminal0.5
contour and large BC errors. Reason: limiting pure-phase amplification has
conditional value but is not a sufficient coupled preconditioner; bounded
spatial weights do not replace equation-scale balancing. Cap101 reproduces
wrong-endpoint concentration saturation. Rejected: promoting the screened
seed42 win, hiding the second-seed reversal/last-window errors, cancelling
pre_scales after failed controls, attributing all failure to KKS or saturation,
or claiming universal impossibility. Fresh original is primary; historical
controls remain labelled and untouched. Nine focused tests and ten-checkpoint
CPU/config/initialization audits pass. Relation: corrosion-bounded-residual.

## 2026-10-25 — Explain residual scaling with schematic and measured visuals

Decision: use a normalized latent-residual schematic with compression factor
sech^2(u) shared by melting and interface-centre-normalized corrosion, and a
separate measured frozen-checkpoint AC allocation graphic. Show bounded cap11
as a distinct finite weight, not the exact transform. Reason: the user asks
for intuition and illustrations rather than more algebra. Rejected: claiming
physical-field error equals residual, suggesting tanh alone changes the loss,
assuming gradient saturation is completely removed in a coupled network,
drawing fabricated training trajectories, or hiding seed-dependent corrosion
results. Relation: residual-visual-explainer and corrosion-bounded-residual.

## 2026-10-25 — Audit concentration fidelity and qualify stagger comparisons

Decision: separate geometry-induced concentration error from c_L/q errors and
verify actual stagger execution before attributing transformed failure to bulk
weighting. Reason: the user correctly notes that small phase error does not
make concentration imbalance unimportant. Research controls all disable stagger
and their runner has no stagger activation path; production alternates PDE
losses only during warmup, without freezing fields/parameters. Rejected:
calling amplified concentration error a defect of the transform, equating
transformed AC imbalance with reference-c error, claiming current controls test
the full original staggered scheme, or silently assuming a config-only toggle
works. This audit does not introduce a new formulation or launch training.
Relation: corrosion-concentration-stagger-audit, corrosion-latent-mechanism.

## 2026-10-25 — Preserve concentration/transport accuracy as a separate target

Decision: qualify earlier bulk-weighting interpretation and retain c_L/q/Dq/CH
metrics independently of phi/total-c L2. Seven saved-run audits show seed42
bounded total c L2 improves0.04722->0.01928 while c_L slightly worsens and graph
Dq error2.94->8.47; stable raw-output checks rule out simple reconstruction
roundoff. Saturated wrong constant concentration can instead have tiny CH
residual, so both residuals and field/boundary errors matter. Also reproduce
production stagger cache defect: masked weights saved as EMA can zero both
PDE coefficients at switches without refresh. Research runner now rejects
nonzero stagger until scheduling is actually wired. Reason: user seeks to
solve concentration imbalance, not hide it; all prior controls had stagger off.
Rejected: declaring bulk attention harmful, labelling shared-network loss
alternation frozen-field solves, treating config-only toggles as working,
claiming concentration value errors are uniformly large, or asserting a
stagger benefit before a matched2x2 trial. Production/defaults stay untouched.
Relation: corrosion-concentration-stagger-audit and corrosion-bounded-residual.

## 2026-10-25 — Execute corrected stagger/residual paired controls

Decision: repair persistent adaptive weights to exclude temporary masks/bias,
wire explicit activation bits into the research step, and run four fresh
seed42 original/full-latent x stagger0/1000 controls at5000 updates/50 s.
Use inherited25-update AC-first blocks and existing GradNorm refresh25 in
research, while testing nonaligned switches against production refresh behavior.
Keep KKS, soft IC/BC, physical/reference model and AC1e-7/CH1 unchanged.
Reason: user requests execution and concentration fidelity rather than hiding
bulk imbalance. Rejected: config-only toggles, forced-refresh-only bug masking,
reusing old off controls as the only baseline, treating alternating losses as
frozen fields, removing scales simultaneously, or choosing metrics/checkpoints
to claim improvement. Production default schedule is not changed. Relation:
corrosion-stagger-experiment and corrosion-concentration-stagger-audit.

## 2026-10-25 — Diagnose failed joint replay before interpreting stagger

Decision: retain all four completed paired runs and add one explicit archived
joint-step replay, using the current evaluator but the saved original make_step.
Reason: even the new stagger-off phase control collapses (phi/c0.5690/0.5468),
unlike the previous0.03984/0.04722 result despite identical saved config apart
from run name and identical initialization bytes. A real full-sized first-batch
CPU FP32 probe finds exactly equal loss, weights and parameter gradients with
the new all-true mask; this does not prove GPU trajectory reproducibility.
Rejected: interpreting failed baseline as a stagger benefit, blaming dynamic
mask/fusion without evidence, overwriting runs, or promoting a new default.
The supplemental control isolates the training step from evaluator changes;
it uses the same5000-update budget and preserves explicit override provenance.
Relation: corrosion-stagger-experiment.

## 2026-10-25 — Retain defaults after negative corrected stagger controls

Decision: retain original/KKS/pre-scales and existing schedule defaults, while
keeping the independent production raw-weight-state bug fix. Four corrected
5000-update/50 s controls finish but all fail: terminal phi~0.569, c~0.547,
c_L near zero, free q relative error~5.337 and Dq error~1. Actual on-schedule
counts500/500/4000 and positive adaptive weights pass independent verification.
Reason: loss alternation does not rescue concentration in this trial; even the
fresh original joint arm fails to reproduce the earlier accurate trajectory.
An archived original-step replay also fails. CPU first-batch gradients match
exactly; repeated identical-input GPU gradients vary in both old/new steps
(max relative1.12e-5/4.41e-4 in the recorded probe). This measures numerical
variation but does not isolate its source or prove causality for collapse.
Rejected: promoting small loss/transient dips, removing pre-scales, claiming
stagger is generally ineffective, replacing historical good results, or blaming
the new mask uniquely. Next separate diagnostic: establish stable current-
runtime joint replay before another optimization ranking. All outputs and
failed GPU equivalence-probe thresholds are retained in the archived report.
Relation: corrosion-stagger-experiment and corrosion-concentration-stagger-audit.

## 2026-10-25 — Separate boundary and initial-interface transport drive

Decision: audit pit-mouth and outer-solid Dirichlet errors separately, alongside
curved-pit IC and q/Dq, in accurate/collapsed saved checkpoints. Use exact-BC
substitution only as a frozen-field sensitivity probe, not a new solver or
training improvement claim. Reason: the user identifies boundary precision as
a possible cause of absent concentration gradients. The implemented KKS map
has q=c_L-c_le; pit targets imply q=-c_le, solid targets q=0, and analytic IC
c=c_se*h(phi) implies q=c_le*(h(phi)-1). A globally wrong c_L~0 can satisfy the
pit mouth while losing solid/initial gradients. Check these identities and
possible IC/Dirichlet corner mismatch explicitly. Rejected: treating total-c
BC MSE as concentration-drive accuracy, assigning a permanent Dirichlet value
to the moving arc, assuming pit-mouth precision alone is sufficient, or
changing physical BCs without evidence. Relation: corrosion-boundary-drive-audit.

## 2026-10-25 — Prioritize scaled concentration drive, not pit precision alone

Decision: qualify the boundary hypothesis with split checkpoint evidence and
propose an explicit normalized-s concentration BC ablation before any promotion.
Here s=c_L/c_le, with pit/solid targets0/1 and IC targeth(phi_0). Reason: the
collapsed original already has sampled pit c error1.99e-9 but solid c error
0.0356643 (the whole transport range); its initial Dq RMS is1.69e-6 versus
reference4.29762. The accurate checkpoint has solid error2.63e-4 and initial
arc q RMSE/c_le0.03496 versus collapsed0.70496. Frozen pit clamping has almost
no effect; solid clamping creates a boundary layer without directly restoring
the initial interface. Also disclose finite tanh IC/zero-mouth corner mismatch
(phi up to0.04949,c0.007105 on sampled mouth points), without silently changing
physics or claiming the checked reference is wrong. Rejected: requiring only
higher pit-mouth accuracy, interpreting total-c gradients as CH transport,
claiming BC causality from terminal association, guaranteeing normalization
avoids tanh saturation, or conflating loss normalization with a physical change.
No training/default/numerical implementation change. Relation:
corrosion-boundary-drive-audit and corrosion-stagger-experiment.

## 2026-10-25 — Execute normalized concentration data controls

Decision: add research-only physical/s-BC/s-BC+IC modes, keeping the legacy
make_loss_vector API physical for archived callers. New normalized factory
uses s=(1+tanh(raw_c))/2 directly, validates KKS/c_se1/c_le>0, keeps phase
targets and both PDE residuals unchanged. All six new controls use graph-node
analytic IC with declared Dirichlet nodes overriding at0 s, exactly the
existing independently solved graph initial state. This changes IC sampling,
not the declared discrete problem; no new continuous IC or hard constraint is
invented. Keep legacy random-interior IC as an explicit option. Probe XLA GPU
deterministic-ops before training; do not silently fall back if unsupported.
Reason: user requests action on missing concentration drive and corner issue.
Rejected: comparing normalized runs only against older random-IC controls,
normalizing BC and IC together without a BC-only arm, changing physical BCs,
clamping the moving arc, removing pre-scales simultaneously, using reference
trajectory targets or promoting a one-seed result. Relation:
corrosion-normalized-data and corrosion-boundary-drive-audit.

## 2026-10-25 — Require measured deterministic GPU controls

Decision: run the new cohort with explicit XLA_FLAGS=--xla_gpu_deterministic_ops=true
and a separate compilation cache, recording the flag in each summary. A small
scatter/JVP test and the actual full-batch archived old/new GradientRecorder
probe both execute on this GPU. Four identical-input calls in each path have
exactly zero repeated loss/gradient differences, unlike earlier unflagged
probes. Reason: reduce an established uncontrolled variation before judging
normalization. Rejected: silently changing precision/operator, assuming the
flag guarantees every future trajectory, or hiding historical results. A
separate same-configuration trajectory replay is still needed. Relation:
corrosion-normalized-data and corrosion-stagger-experiment.

## 2026-10-25 — Overlap independent deterministic controls

Decision: replace the serial launcher only, preserving/adopting its original
unchanged phase/physical worker PID47641, and run at most three independent
GPU workers with preallocation disabled. Same commands, seeds, data, flags and
budgets; no FEniCS work. Reason: measured deterministic training costs~0.20 s
per update on RTX3090 while using~2.6 GiB and~54% GPU utilization; CPU benchmark
is slower (~0.389 s/update), so independent concurrency reduces elapsed waiting.
The interrupted serial launcher is preserved as corrosion-normalized-serial-start.py;
its training child remains running. Rejected: truncating budgets, changing
physical precision/operator, restarting the first training run, or comparing
concurrent wall times as optimizer speed evidence. Whole-trajectory replay
still required; roundoff across configurations is not assumed identical.
Relation: corrosion-normalized-data.

## 2026-10-25 — Align BC samples with graph initial data before formal controls

Decision: stop and preserve the three incomplete phase pilot workers, record
last logged/evaluated updates and reason, and use graph boundary nodes as well
as graph IC nodes for the formal six controls under new run names. Add an
explicit random/matched_graph boundary-sampling field, preserving legacy paths.
Reason: graph IC fixes phi0.05103 at the non-Dirichlet mouth endpointx0.45,
while a random zero-BC sample lies atx0.450552. Their t0 target jump requires
a spatial slope~92.4, versus the graph's resolved endpoint-to-neighbor spacing
0.01. Keeping off-grid BC with nodal IC adds a sharper constraint than the
chosen reference discretization. This correction is based on target geometry,
not observed winning/losing training metrics. No smooth physical IC or moving
boundary condition is invented. Rejected: silently treating partial runs as
5000-update controls, overwriting/restarting their folders, leaving the extra
off-grid corner constraints in an allegedly matched graph study, or changing
BC values/physical PDE. Final cohorts all keep BC/IC point sets identical.
Relation: corrosion-normalized-data.

## 2026-10-25 — Probe initial transient without changing the training problem

Decision: independently integrate the same graph ODE over5e-6 s and0.05 s,
using only an equivalent Tc rescaling, while the formal controls run unchanged.
All four rate coefficients scale linearly with Tc (asserted), so this samples
the original physical autonomous ODE earlier rather than changing its physics.
Reason: normalized IC restores initial q/Dq, while later transport error remains
large; check the early layer and current c_L output-map representability before
blaming residual scaling alone. This diagnostic does not replace reference,
feed trajectory targets into training or affect the matched cohort. Rejected:
guessing an early time scale, changing t_min mid-cohort, or claiming an early-
transient cause before measurement. Relation: corrosion-normalized-data.

## 2026-10-26 — Validate BC-only gain without hiding transport error

Decision: finish independent six-run audit, fully replay the physical seed42
baseline and run paired seed7 phase/physical versus phase/s_bc5000-step
controls. Formal seed42 terminal phi/c: phase physical0.57072/0.54629,
s_bc0.01177/0.01402,s_bc_ic0.41937/0.44152; latent physical0.56722/0.54568,
s_bc0.42001/0.44036,s_bc_ic0.44363/0.46614. Reason: BC-only gives a strong
field gain, but terminal Dq error12.13 is poor, while stronger IC only improves
initial drive. Latent data controls do not justify promotion. Rejected:
promoting a one-seed field win, hiding Dq with total-c L2, assuming accurate
initial data guarantees later dynamics, or treating quota-blocked tool reads
as completed actions. The earlier tool approval-service usage-limit failure
is resolved by a normal successful retry after the user's continue request;
no approval check is bypassed. No production default change yet. Relation:
corrosion-normalized-data.

## 2026-10-25 — Date correction and spatial transport audit

Correction: the preceding entry headed2026-10-26 was written on2026-10-25
(verified UTC host clock); its numerical records are unchanged. Decision:
locate the BC-only candidate's remaining Dq errors and reconstruct the exact
fixed100-batch core coverage, including boundary/interface/bulk and never-
core regions. Reason: independent CPU audit confirms terminal Dq relative
error12.13 and native CH RMS~7 despite low field L2. Held-out BC errors are
also retained. Rejected: dismissing transport error as reconstruction noise,
assuming every graph row is trained by a finite fixed pool, or changing
sampling before measuring where the error resides. This is read-only; no
cohort or validation parameter changes. Relation: corrosion-normalized-data.

## 2026-10-25 — Complete normalized-data controls and retain transport qualification

Decision: deliver original-residual+s_bc as an explicit field-improving research
option using matched graph BC/IC; preserve production and legacy research
defaults, KKS and AC1e-7/CH1 scales. Completed5000-update/50 s seed42 phi/c
falls0.57072/0.54629->0.01177/0.01402; seed7 falls0.57042/0.54746->
0.00620/0.00738. Full latent and stronger IC normalization are not promoted.
Reason: the field gain repeats, but free-node terminal Dq relative errors
12.13/1.10 and late fluctuations remain. For seed42,99.9507% of squared Dq
error lies in the worst1% of nodes, chiefly near mouth endpoints; the dominant
row is sampled and has nonzero output derivative. This does not establish a
unique optimization remedy. Eight independent CPU audits,16 focused tests and
a full exact5000-update baseline trajectory replay validate the recorded
comparison without resolving earlier historical divergence. Rejected: hiding
transport error behind total-c L2 or favorable regional metrics, removing
pre-scales, claiming a transformed-residual win, or replacing production
defaults on field accuracy alone. Archive all sources/metrics/figures and
preserve every completed, replay and explicitly stopped run at direct paths.
Relation: corrosion-normalized-data and corrosion-boundary-drive-audit.

## 2026-10-25 — Separate transport evaluation from outlier weighting

Decision: optimize the normalized-BC research candidate with explicit raw-KKS
edge-difference transport and CH RMS loss controls, preserving physical PDE,
reference, KKS output, AC1e-7/CH1, nodal data and5000-update budget. Derivation:
q=cle*(tanh(v)-1)/2 follows directly from c=cle*s+dc*h(phi), and graph action
sum_j w_ij(q_i-q_j) equals diag*q+off for the fixed graph. RMS and L1 have
residual units but different gradients; an explicit negligible smooth-zero
floor will prevent undefined RMS gradients at zero. Reason: localized Dq
hotspots and native/stable residual differences were independently measured.
Rejected: assume floating-point cancellation is the unique cause, change
physical BCs or graph, feed reference gradients into training, oversample
hotspots without accounting for an objective change, or claim RMS is a proven
fix before matched experiments. Legacy code paths/defaults must stay explicit
and compatible. Relation: corrosion-transport-optimization.

## 2026-10-25 — Freeze checked transport controls with cancellation scope measured

Decision: execute a complete phase2x2 evaluation/norm screen plus latent/raw/RMS
using identical s_bc/nodal data,50 s,5000updates and deterministic GPU flags.
Include a fresh legacy-L1 baseline rather than relying only on historical
trajectories. Reason:19 tests pass and actual GPU legacy first-batch losses,
weights and parameter gradients match saved sources exactly. Frozen accurate
model native-versus-stable CH evaluation error falls0.003003->0.000229, but
CH RMS remains~7.00367; evaluation cancellation is not the principal hotspot.
Rejected: present reduced roundoff as improved trained physics, truncate
unfavorable controls, change sampling or scales within the screen, or use
concurrent wall times as optimizer-speed evidence. Sources remain frozen
through the cohort. Relation: corrosion-transport-optimization.

## 2026-10-25 — Distinguish nodal BC accuracy from neighboring free-node transport

Decision: retain the planned loss/evaluation controls rather than add a hard-BC
training change in response to the remaining hotspot. Reason: frozen s_bc
seed42/7 model q substitution by exact prescribed graph BC values leaves Dq
relative errors12.13297->12.13328 and1.10441->1.10456, respectively. This
isolates the finite nodal BC-value contribution, not all effects of boundary
geometry on fitting. Free-node concentration structure remains defective.
The new legacy baseline also matches the previous1000-update checkpoint bytes
exactly. Rejected: claim tighter boundary values alone resolve the remaining
transport defect, infer successful training from a frozen substitution, or
rank early RMS transport improvement without phase/c accuracy. Relation:
corrosion-transport-optimization.

## 2026-10-25 — Test bounded phase weighting after concentration-data correction

Decision: add one existing cap11 bounded-phase/raw-edge/L1 control, queued
until the first three workers exit, keeping maximum three GPU jobs. Reason:
prior bounded tests used different physical/random data losses; the new s_bc
cohort corrects the concentration-drive fitting scale. Test this combination
against the present phase/raw-edge/L1 arm and full latent/raw-edge/RMS arm,
without claiming a pure phase-formulation comparison against the latter.
The bounded-versus-phase pair holds CH norm/evaluation fixed. No new numerical
source, loss formula, extra scale removal or reference prior is introduced.
All six sources remain identical; this adds one5000-update cold start to use
the last wave's free GPU slot. Rejected: assume the earlier mixed-seed bounded
outcome generalizes across this changed data objective or silently switch the
production residual. Relation: corrosion-transport-optimization.

## 2026-10-25 — Prepare a late-rate control without altering frozen workers

Decision: prepare a separate research-only optimizer helper preserving the
original SOAP/exponential schedule through3000updates, then continuously
reducing its rate to1e-5 at5000. Do not wire or launch it until all six current
workers have captured their frozen sources; test schedule and actual SOAP
updates first. Reason: seed42 baseline has phi/c0.00295/0.00347 at3800 but
0.01458/0.01734 at4200, and its unchanged final learning rate is~77% of the
initial1e-3. This motivates a controlled late-refinement test if current
variants do not give stable joint gains. It adds no updates, physics, hard IC,
reference prior or optimizer-state reset. Rejected: choose a favorable transient
checkpoint as the new final result, change active workers, or simultaneously
change the loss norm/scales when testing the schedule. Relation:
corrosion-transport-optimization.

## 2026-10-25 — Validate raw-edge gain and a controlled late-rate refinement

Decision: after all six initial workers capture identical original sources,
wire the separately tested research-only late-rate helper and queue three
more cold starts: raw/L1 tail seed42, raw/L1 legacy-rate seed7, raw/L1 tail
seed7. First3000updates retain1e-3*0.95^(step/1000); the remaining2000 decay
continuously to1e-5, with no state reset or additional updates. Reason:
raw/L1 final5000 phi/c0.008835/0.010425,q0.013319,Dq1.70254 improves all
listed seed42 terminal metrics, while late variability remains and cold RMS
fails fields. Both seeds/rate arms are predefined before tail results; retain
all negatives. At most three GPU workers. The core optimizer stays unchanged;
new snapshots explicitly add the helper and identify runner/config wiring
differences, with original numerical function ASTs checked. Rejected: modify
active frozen workers, silently mix source versions, resume model-only files
with invented optimizer state, add training steps, or claim roundoff reduction
alone proves the cause of trained gains. Relation: corrosion-transport-optimization.

## 2026-10-25 — Validate bounded/raw/L1 field gain without hiding q tradeoff

Decision: add a seed7 cap11/raw/L1 cold start after all three later workers
have started and a slot frees, maintaining maximum three GPU jobs and no
source changes. Reason: bounded seed42 final phi/c0.001433/0.001719 is far
below raw original0.008835/0.010425, but q0.017305 is above raw0.013319 and
Dq1.5004 remains appreciable. This is a field candidate, not a validated full
transport winner. Preserve5000updates,50 s and all other data/scales. Final
audit expands to13 models (ten new, three prior); original rate/tail and
bounded alternatives remain separately ranked. Rejected: promote one final
field dip without seed validation, omit concentration checks, or silently
stop the already queued late-rate tests. Relation: corrosion-transport-optimization.

## 2026-10-25 — Test late RMS after second-seed concentration regression

Decision: run a final paired L1->RMS continuation control for seeds42/7: first
4000joint updates identical to raw/L1, last1000 switch only CH reduction to
RMS, with the same optimizer/state/BC/IC/scales/legacy rate and5000-update
budget. Add explicit disabled-by-default ch_rms_after field and validate an
initial L1 norm and GradNorm-refresh alignment. Reason: raw seed7 final phi/c
0.004225/0.005006 improves prior0.006202/0.007379, but q/Dq0.009607/1.7298
regresses from0.006203/1.1044; tail seed7 also regresses q/Dq0.010414/2.7319.
Cold RMS failed geometry, whereas later concentration outliers still need
attention. The final two controls test whether a correct field basin permits
RMS refinement. All prior ten sources were checked frozen before wiring;
no prior worker changes. Maximum three GPU jobs. Rejected: hide seed7
transport regression, promote field error alone, assume a late RMS benefit
without measurement, extend an existing run beyond5000 or add trajectory
supervision. After these12 new controls, report the full tradeoff rather than
continue an open-ended parameter search. Relation: corrosion-transport-optimization.

## 2026-10-25 — Close transport study with field gain and explicit concentration tradeoff

Decision: retain original phase/KKS/scales/defaults; deliver raw-KKS edge
transport as an optional field/roundoff improvement, without all-metric
promotion.12 fresh5000-update controls and15-model CPU audits finish. Raw/L1
phi/c improves seed42 0.01177/0.01402->0.00884/0.01042 and seed7
0.00620/0.00738->0.00422/0.00501; q/Dq improves seed42 but regresses seed7
0.00639/1.1044->0.00990/1.7298 (free nodes). Tail improves seed42 but seed7
Dq becomes2.7319. Bounded gives seed42 phi0.00143 but seed7 fails0.4220;
its seed42 late median0.01813 is worse than raw0.00719. Final4000L1+1000RMS
controls give phi0.10172/0.04770 and do not solve concentration/phase jointly.
Reason: scalar residual emphasis alone does not yield a reliable physical win.
22 focused tests, exact5000 baseline replay and exact pre-tail3000/pre-RMS4000
parameter/loss/evaluation prefixes pass. All outputs, adverse controls and
source schemas remain at direct paths. Rejected: call a field win solved
transport, select one seed/dip as default, remove pre-scales, promote full
latent or late RMS, or continue an open-ended parameter search. Archive this
completed controlled study. A separate next study may test concentration-only
parameter blocks/true field freezing; its benefit is unmeasured. Relation:
corrosion-transport-optimization and corrosion-normalized-data.

## 2026-10-25 — Display matched corrosion fields without selecting a favorable arm

Decision: show seed42 final5000 original and stable raw-KKS/edge L1 fields at
physical0/10/25/50 s, with unchanged reference, shared color scales, interface
contours, signed errors and separately scaled q. Reason: the user requests
representative current physical fields after the L2 comparison. The original
already uses s_bc/matched IC/BC. CPU reload and terminal-summary checks pass.
Keep the worse initial q fit visible (0.06039->0.26282) alongside positive-time
phi/c improvement. Rejected: present only the favorable tail/bounded seed42
terminal dip, conceal initial mismatch, or infer all-seed transport success
from visually similar total concentration. No training or defaults change.
Relation: corrosion-physical-field-gallery and corrosion-transport-optimization.

## 2026-10-25 — Show electropolish extra bands and distinguish the older pilot

Decision: display existing seed42 original/transformed final5000 fields at
0/1/2.5/5 s against the validated graph reference, with shared scales, phi0.5
contours, signed errors and5 s centerline profiles. Reason: the user requests
the analogous electropolish view. Both models have three vertical crossings
per column at all selected positive times, reference one; transformed terminal
phi/c L2 worsens0.28604/0.29443->0.34398/0.37920. CPU reload and all selected
norms reproduce saved results. Explicitly identify these as earlier physical-
data original/full-latent pilots, without later corrosion s_bc/raw-edge changes.
Rejected: imply corrosion's latest improvements have been tested here, rank
solutions only by nearest-interface distance, or infer a unique cause from
the images. No new training, physical/default changes or Git history operation.
Relation: electropolish-physical-field-gallery and coupled-latent-residual-experiments.

## 2026-10-25 — Optimize electropolish with data and temporal-window controls

Decision: isolate matched nodal IC/BC and normalized concentration BC objectives
for original/full-latent phase residuals at5 s/5000 SOAP updates/lr1e-3. Add a
separate explicitly validated time-window curriculum if band defects remain,
with second-seed validation of promising settings. Reason: initial fits are
good while both pilots create extra bands at positive times. Corrosion data
normalization is a motivated test, not an established electropolish remedy.
Temporal sampling can strengthen early evolution without prescribing interface
motion or using reference trajectory values. Keep KKS/PDE/scales/reference and
soft ICs; retain q/Dq and topology alongside phi/c L2. Rejected: impose a
reference-shaped output, monotonicity constraint, extra labels or longer budget,
or assume the original residual is already accurate. Relation:
electropolish-field-optimization.

## 2026-10-25 — Recover historical electropolish context without mixing controls

Decision: evaluate historical SOTA checkpoints read-only on the current matched
101x51 reference and retain them as context, separate from the new controlled
cohort. Reason: SOTA ckpt005000 gives phi/c L2 0.02608/0.03106 and one vertical
interface per column, unlike the poor reduced pilots; ckpt005800 gives
0.01996/0.02388. Training used301x151 full spatial batches, lr0.005, Nt50,
stagger1000 and a6000-update configuration, so these are cross-discretization
evaluations, not evidence for a single optimization cause or equal budgets.
Production zero-based checkpoint labels also differ from completed-update
research labels. Physical parameters/rough surface/time scales are checked
identical; no checkpoint/artifact is altered. Rejected: present pilot defects
as the best result ever available, or attribute the historical gain uniquely
to stagger/grid/lr. Keep the predefined current6 controls running. Relation:
electropolish-field-optimization.

## 2026-10-25 — Predeclare current-baseline replay and independent electropolish validation

Decision: after six seed42 controls complete, run current-code random-IC/random-BC
original controls in seeds42/7 and one seed7 nodal-data candidate. Choose the
candidate by lowest final5000 terminal phi+c L2 among those with exactly one
vertical crossing in every column at all21 saved times; if none qualify, stop
selection and diagnose. Reason: historical poor pilots differ in sampling and
runtime/source history, and older SOTA differs in grid/batching/rate/stagger.
Contemporary random-data controls isolate the nodal-data cohort under the
same current source/deterministic runtime; seed7 tests selection robustness.
No earlier checkpoint substitution, new physical prior or budget extension.
Retain q/Dq separately because the declared field criterion is not a transport
criterion. All queued workers wait until six complete; max3 GPU jobs. Relation:
electropolish-field-optimization.


## 2026-10-25 — Close electropolish study with topology recovery and explicit seed tradeoff

Decision: retain original phase/KKS/scales/production defaults and deliver
full-grid analytic IC/graph-node BC/s_bc as an optional single-interface field
candidate. Nine5000-update/5 s runs,11-model CPU audits and3 focused sampler
tests complete. Current random seed42 phi/c0.290928/0.299013 becomes
0.002106/0.002518; seed7 candidate0.002389/0.002869 is worse than successful
random0.001138/0.001358. q free improves both seeds (seed42 0.15809->0.00310,
seed7 0.01151->0.00500), but seed7 Dq0.03776->0.05838 and c_t0.02941->0.06225
regress. Candidate late phi median improves in both observed seeds despite
seed7's worse endpoint; do not substitute it for the terminal comparison.
Both candidate seeds retain one interface at all21 times. Time-window
curriculum reduces full-latent phi0.5194->0.04677/eliminates extra bands, yet
remains less accurate than original; original-window endpoints/transport do
not beat no-window counterparts. Reason: large seed42 field/topology recovery
is verified without demonstrating all-metric/every-seed superiority. Grid ICs
use more known initial-value samples, not reference trajectory labels, so equal
update budgets do not imply equal work. Source/config/initial/checkpoint,
finite JSON/images/links/syntax/diff checks pass; all processes exit. Archive
full controls, historical context and counterexamples. Rejected: universal
promotion, conceal successful random seed7 or transport regression, attribute
the combined IC/BC strategy to one unique cause, call lower residual solved
physics, or extend into open-ended tuning. Relation: electropolish-field-optimization.


## 2026-10-25 — Plot raw electropolish training L2 with both seeds and metric scopes

Decision: show four current-source random/candidate histories in separate
phi/c panels, with shared logarithmic scales, raw200-update evaluations and
explicit terminal5 s versus pooled21-time definitions. Keep the successful
random seed7 control and visible late oscillations. Reason: seed42 improves
strongly but seed7's candidate endpoint is worse, so one selected trajectory
or smoothing would obscure the observed tradeoff. Rejected: identifying this
original-residual candidate as a full-latent result, replacing endpoint L2
with late-window medians, or treating equal updates as equal compute. Four
26-point histories and saved summary endpoints pass checks; plots and direct
source paths archived without retraining/default changes. Relation:
electropolish-convergence-curves and electropolish-field-optimization.


## 2026-10-25 — Select a saved phi checkpoint for the requested3x5 electropolish panel

Decision: rank all45 saved1000-update checkpoints across the completed current
nine-run cohort by logged terminal phi relative L2. The selected random-data
seed7 checkpoint005000 has0.001137819, lower than the nodal-data candidate.
Reason: the user now requests the best phi checkpoint; this figure's criterion
is explicit and differs from the earlier seed42 phi+c strategy selection.
Reload on CPU, verify against saved predictions, then show only phi reference,
prediction and pointwise absolute error at t*=0,.25,.5,.75,1 with common scales.
Rejected: choose a favorable time/checkpoint separately for each column, label
the chosen random baseline as the improved strategy, or claim it is best over
unsaved models and all possible metrics. No training/default changes. Relation:
electropolish-best-phi-panel.


## 2026-10-25 — Complete electropolish3x5 phi comparison with shared error scaling

Decision: archive the requested three-row/five-time phi panel using selected
random seed7 checkpoint005000. CPU replay agrees with saved GPU phi within
1.61e-6 and reproduces terminal L2=0.001137826. Common field0–1 and absolute
error0–0.01740267 scales preserve comparisons across times. Reason: one
checkpoint and one absolute-error scale avoid time-by-time model or visual
selection. Five per-time metrics and all45 ranked checkpoints/direct paths
are retained with raw plotted fields. Rejected: per-panel error normalization
or implying a terminal-selected baseline proves a universally better strategy.
All figure/artifact checks pass; no training/default changes. Relation:
electropolish-best-phi-panel.


## 2026-10-25 — Promote observed terminal-field SOTA through canonical train.py entries

Decision: honor the new user request to promote best verified terminal-field
presets, including seed: corrosion bounded eta0.1/raw-edge L1/s_bc/nodal data,
seed42; electropolish original/physical/random data,seed7; retain melting
IC-only latent/SOAP,seed42. Rank KKS final5000 checkpoints by phi+c, melting
by graph-reference phi. Reason: the user now requests default SOTA rather
than the previous policy of retaining legacy defaults; this authorization
supersedes earlier no-promotion decisions. Both KKS winners have seed and
transport limitations, which remain explicit in READMEs/index. Preserve
legacy presets and dispatch canonical train.py to the validated KKS engine
instead of reimplementing its optimizer/loss loop. Extract unchanged pure
samplers to avoid importing CLI modules from that engine. Rejected: claim
universal/cross-seed or transport SOTA, silently use stronger motion priors,
change physical models/pre-scales, overwrite saved runs, or rerun costly
training solely for reorganization. Relation: phasefield-sota-defaults.


## 2026-10-25 — Complete three-case SOTA default and train.py consolidation

Decision: promote the user-authorized observed terminal-field winners through
canonical train.py/train_base.py in all3 cases, retaining explicit legacy
configs and original shared numerical updates. READMEs/index give resolved
settings, winning seeds, direct checkpoints/references and mixed robustness/
transport evidence. Corrosion bounded seed42 phi/c0.001433/0.001719 is not a
seed7 or Dq remedy; electropolish original/random seed7 0.001138/0.001358 does
not rescue seed42. Melting IC-only latent/SOAP retains graph phi6.1097e-5.
Reason: fulfill the requested best-observed defaults without converting one
endpoint into a universal strategy claim. Source/data helpers avoid importing
CLI modules; fresh named outputs and deterministic GPU configuration preserve
the declared entry behavior. Configs/same-CPU initial arrays/samplers match the
saved studies; CPU-vs-GPU initial draw rounding max4.77e-7 is explicit. 30
numerical and3 final entry tests,3 actual reduced CPU entry/save smoke checks,
syntax/paths/links/JSON/artifact inventory/diff validation pass. A new test
stub initially returned MagicMock instead of the trainer's None; only that
affected entry suite was rerun after correction. Rejected: overwrite old
models, rename external artifacts, silently ignore unsupported legacy switches,
claim full cold-start reproduction without rerunning5000 updates, or repeat
unchanged expensive numerical tests. Relation: phasefield-sota-defaults.


## 2026-10-25 — Stop treating winning seeds as strategy parameters; predeclare2026 validation

Decision: test current corrosion/electropolish/melting strategies once each
at new seed2026, exactly5000 updates and the same physical horizons/configs.
Treat random seed as recorded run provenance, not a tuned strategy component.
Reason: user rejects seed-dependent SOTA selection and asks for independent
stability evidence. Keep fixed geometry/data/pool/evaluation RNGs to isolate
the existing train.seed-controlled initialization/time streams, documenting
this scope. Rank/report final states and late variability, with q/Dq/topology
for KKS; do not substitute intermediate checkpoints or reroll failed runs.
Retain serialized seed metadata for direct checkpoint compatibility. Rejected:
choose a successful seed after looking, reduce budgets/horizons, silently tune
losses/sampling, or call one extra success a cross-seed guarantee. Relation:
phasefield-seed-stability and phasefield-sota-defaults.


## 2026-10-26 — Move canonical random seed from strategy configs to run CLI

Decision: canonical train_base configs omit train.seed; all3 train.py entries
accept --seed, resolved into copied saved-run metadata with a common untuned
default42. Old serialized config seeds remain loadable, with explicit CLI
seed overriding them. Reason: user explicitly rejects seed as a strategy
parameter; selecting seed7 to make electropolish's default appear accurate
would continue the selection bias. Preserve that best run as history, not a
promised default result. Runtime resolution handles locked absl configs and
preserves the caller. Controls already launched at2026 before this API edit;
their loaded configs/source snapshots/math stay unchanged. Actual argv is
retained and the launcher reproduction source uses --seed. Rejected: discard
seed provenance, change RNG algorithms/geometries/pools during validation,
or claim moving the CLI repairs stochastic optimization. Relation:
phasefield-seed-stability.


## 2026-10-26 — Complete predeclared seed validation; reject stable-SOTA claims for failing strategies

Decision: retain and report all3 final5000 seed2026 states, no rerolls or
intermediate substitution. Corrosion bounded phi/c0.407016/0.431025, late phi
median0.404946 and false phase band/2 liquid components demonstrate failure
(seed7 also failed). Independent Dq free error4.01390. Electropolish original/
random phi/c0.00283171/0.00342674 and one interface at all21 times reproduce
low fields, but earlier seed42 failure remains. Melting full-grid graph phi
5.98573e-5 matches prior6.10970e-5; this supports two observed initializations,
not a statistical guarantee. Reason: best-seed promotion was inadequate as a
strategy stability criterion. Canonical configs now exclude seed; run-only
--seed has common untuned default42, recorded only in resolved metadata with
legacy config compatibility. Preserve current mathematical settings for this
fixed-control comparison, without inventing a robust replacement.10 focused
runtime/melting tests,18 legacy preset parity checks, source/config isolation,
all3 independent CPU field/transport/topology replays, raw curves and galleries,
paths/JSON/syntax/image/link/diff checks pass. All workers finish/GPU idle;
3 new run directories indexed, train.log retained with checkpoints; old assets
unchanged. Rejected: hide corrosion failure behind seed42, describe the new
electropolish success as universal stability, conflate sampled/slice/full L2,
or claim seed alone uniquely explains all stochastic optimization mechanisms.
Relation: phasefield-seed-stability and superseding seed-based SOTA selection
in phasefield-sota-defaults.


## 2026-10-26 — Diagnose fixed-data randomness hypothesis using common saved-model probes

Decision: distinguish fixed IC/BC data, fixed PDE core pools and changing
initialization/time streams; compare successful and failed models on common
full-grid/time/BC/IC/residual diagnostics before attributing seed sensitivity
to sample randomness. Reason: user asks for the mechanism, while corrosion
already uses all nodal IC/BC points and successes share the same fixed data.
No new training or changed physical/default strategy in this diagnostic turn.
Rejected: treat missing randomness as proven cause, infer a local minimum from
L2 alone, or promise resampling cures stiff coupled optimization without a
controlled run. Relation: phasefield-seed-mechanism and phasefield-seed-stability.


## 2026-10-26 — Attribute cross-seed evidence to optimization sensitivity, not proven loss of IC/BC randomness

Decision: report frozen common-grid evidence and causal limits. All nodal
corrosion IC/BC data are present; failed2026 BC error6.28e-5 is smaller than
successful42's2.45e-3, with both initial phi errors~1e-3 or less. Same initial
parameter bytes and configs differing only phase/bounded+run name at seed7
give terminal phi0.00422 versus0.422. Failed bounded2026 full/pool AC losses
1.194/1.139 remain high;35 never-core nodes contain only0.935% phase SSE.
Intermediate successful42 removes extra bands by3000 while2026 retains them.
Reason: this supports state/trajectory-sensitive optimization in the stiff
coupled loss, rather than a sufficient IC/BC missing-randomness explanation.
Electropolish failed42 additionally has full-grid initial phi error0.0792
versus successful~0.0016, so mechanisms need not be identical. Preserve
localized-gradient/sampling hypotheses and distinguish strict local minima
from insufficient fixed-budget convergence.7 final/10 intermediate CPU norms,
reference/coverage normalization, product-rule AD, JSON/syntax/plot/link/diff
checks pass; no new training or production/default change. Rejected: claim
unique causality, declare fixed sampling harmless in all cases, blame GradNorm
caps alone, or promise random resampling cures the problem. Relation:
phasefield-seed-mechanism and phasefield-seed-stability.


## 2026-10-26 — Preserve current results before controlled objective optimization

Decision: user explicitly authorizes a local commit of current modifications;
commit on dev without merge/push. Then test original2026 and frozen-weight
bounded7/2026 with unchanged5000-update budget, spatial samples, physics and
reference. Reason: same-seed7 original/bounded contrast and the verified
|r| grad(w) term motivate an isolated gradient intervention. Frozen weights
retain the forward residual/zero set but define a different update direction;
no improvement or gradient of the original scalar objective is claimed.
Rejected: seed shopping, changing multiple sampling/physics mechanisms at once,
or treating fixed BC data as the established cause. Relation:
corrosion-robust-objective.


## 2026-10-26 — Validate frozen weighting at the previously successful seed too

Decision: add bounded_frozen seed42, queued until an original worker exits,
keeping at most3 GPU workers. Declare it before any new final5000 result.
Reason: improvements on failed7/2026 alone cannot show the modification retains
successful behavior. Compare all3 objectives at42/7/2026 with final checkpoints
and six late-window evaluations. Reject choosing a different seed per objective
or treating good total-field L2 as proof of accurate q/Dq transport. Relation:
corrosion-robust-objective.


## 2026-10-26 — Select corrosion default by observed cross-seed reliability

Decision: change corrosion's canonical formulation from bounded to original
phase, retaining raw KKS CH edges, s_bc, full nodal IC/BC, SOAP/lr1e-3/5000
and every physical parameter. The historical best bounded42 checkpoint remains
recorded separately. Reason: original42/7/2026 all finish with phi<=0.01075 and
c<=0.01273; bounded fails7/2026 near0.4. Original's worst late phi median is
0.00952, whereas frozen7 alone already has0.01463; remaining frozen42 cannot
reverse that worst-case comparison. Frozen weighting rescues the failed bounded
seeds and improves some final transport values, but does not consistently beat
original late field/transport errors; retain it as an explicit research control.
No seed is included in the strategy config, and no single-run L2 or universal
robustness guarantee is claimed. Rejected: leave the known2/3-failing default,
choose a winner by best intermediate checkpoint, or hide q/Dq tradeoffs. Relation:
corrosion-robust-objective.


## 2026-10-26 — Complete controlled frozen-weight study with mixed outcomes

Decision: retain original phase as the revised corrosion default and frozen
weighting as an explicit research option. Four new5000-update/50s runs finish;
all9 final models pass independent CPU field/transport/topology/config audits.
Reason: frozen7/2026 reduce prior bounded phi~0.4 to~0.01, but frozen42 gives
phi/c0.01457/0.01727 and Dq3.01. Original three-seed worst phi/c0.01074/0.01273,
q0.01372, Dq1.757 and late phi median0.009514 are all smaller than corresponding
frozen worst cases. All original/frozen fields have one liquid component over
21 times. Dq errors remain substantial, so no concentration-gradient cure is
claimed. Reject selecting the lowest intermediate model, masking frozen42
regression, attributing failures solely to fixed IC/BC samples, or promoting a
universal generalization claim. Retain historical bounded42 as an individual
field-best record; no old assets move. Archive sources/manifests/raw metrics/
plots and close task; GPU idle. Relation: corrosion-robust-objective.


## 2026-10-26 — Benchmark local FP64 before committing to full training

Decision: honor the user's request to measure this machine first. Run serial
isolated FP32/FP64 workers on identical promoted stored geometry/parameters,
with JAX highest matmul precision, synchronized timings, explicit floating dtype
checks, graph kernels and the real corrosion SOAP/GradNorm step. Report compile,
warm-up, steady timing and memory separately; no full training or default
precision change. Reason: large GEMM alone does not predict this sparse,
small-network, multi-loss workload, and current explicit FP32 data would defeat
an x64-flag-only comparison. Reject an advertised peak-throughput estimate as
a substitute for measurement or claiming L2 improvement from timing probes.
Relation: fp64-performance.


## 2026-10-26 — Separate native GEMM throughput from production compiler policy

Decision: supplement the serial realistic benchmark with GEMM-only runs under
production deterministic=true and the ordinary XLA policy, both highest precision.
Reason: measured strict FP32/FP64 large GEMM ratio alone can conflate hardware
throughput with compiler restrictions; actual sparse training remains the
primary decision metric. Repeat GEMM-only strict32 also verifies a corrected
IR-type diagnostic (initial regex missed shaped xf32 tokens; input/output and
independent numeric checks already passed). No training-policy change or graph
rebenchmark is needed. Relation: fp64-performance.


## 2026-10-26 — FP64 core is feasible for the measured corrosion workload

Decision: report measured FP64 feasibility and retain FP32 production defaults
until a separate accuracy experiment. Eight serial GPU workers and1 IR audit
finish: realistic SOAP/GradNorm mean0.203262->0.226737s/update (~11.5% slower),
peak active1.535->3.063GiB, compile157.0/155.7s.5000-update-only estimates
16.94/18.89min exclude compilation/evaluation/saves. Large4096 GEMM is57.39/
216.04ms (~3.76x); ordinary/deterministic policies give similar values, so do
not attribute the actual result to that flag. Model/data/PDE/gradient/SOAP tensors
are FP64 with exact2x floating storage; only the unchanged Optax scalar LR
schedule remains FP32. Reason: actual measured workload matters more than square
GEMM ratio and this device has memory headroom. Reject claiming an L2 improvement,
a complete5000-step run, literal all-operations FP64, or automatically changing
training precision. Sources/raw samples/dtype evidence archived; checks pass,
GPU idle. Relation: fp64-performance.


## 2026-10-26 — Isolate FP64 arithmetic before changing graph coefficients

Decision: run the approved5000-update corrosion seed42 accuracy control through
the canonical train.py with common FP32-generated parameters/data/time draws
and stored graph arrays promoted exactly. Retain the stored diagonal and audit
its row-sum rounding defect separately against the exact-row-sum reference.
Reason: regenerating geometry, initial RNG draws or diagonal coefficients would
confound arithmetic precision. Reject x64-flag-only training, silent operator
correction and precision default promotion from one run. Model/PDE/SOAP arrays
are FP64; unchanged Optax scalar LR schedule remains FP32. Relation: corrosion-fp64-accuracy.


## 2026-10-26 — Record rather than silently repair stored-diagonal roundoff

Preflight verifies exact GPU initialization replay and identical reference edges/
weights. Stored FP32 diagonal differs from float64 row sums by at most4.8828e-4
(relative3.49e-8); AC coefficient amplifies constant-field defect to502.93,
or5.03e-5 after AC L1 scale. Decision: retain it in the predeclared arithmetic-only
control, report the limitation and do not infer high-accuracy operator equivalence
from matching edge weights alone. Stable CH edge evaluation annihilates constants.
A diagonal-consistent control, if needed, is a separate numerical evaluation
change, not an unreported FP64-only fix. Relation: corrosion-fp64-accuracy.


## 2026-10-26 — Retain FP64 as an explicit control, not the stable default

Decision: close the paired5000-update seed42 FP64 accuracy control and retain
FP32 default. Deliver train.compute_dtype with common FP32 inputs promoted,
unchanged stored diagonal/scales/residuals/SOAP and explicit dtype records.
Reason: independent CPU final phi/c improve0.008835/0.010426 to0.002677/0.003207;
free q halves, Dq1.703->1.220 and CH RMS0.982->0.704. But late phi median only
improves~16%, mean/max worsen, and late Dq median1.706->1.852 worsens. FP32
at4800 already reaches phi0.002689. Frozen-model inference precision changes
fields<1.7e-6, indicating different learned trajectories rather than evaluation
precision alone. Reject final-checkpoint-only claims of lower error floor,
resolved concentration gradients, improved late stability or cross-seed benefit.
One pair is complete; further paired seeds or separately specified row-sum
correction remain potential follow-up. Source/results/plots archived, all
training exits0 and GPU idle; no Git operation. Relation: corrosion-fp64-accuracy.


## 2026-10-26 — Distinguish batched time JVP from point-count speedup claims

Decision: confirm the current shared spatial batch and already-enabled time JVP;
do not claim Nx*Nt-fold acceleration over properly jitted/vmapped pointwise grad.
Reason: all-ones JVP extracts the desired derivatives because cross-time blocks
vanish, while network/AD batch work still scales with point count. Independent
CPU float64 two-field checks match pointwise grad exactly. Python loops/full
Jacobians are different baselines; parameter reverse AD is still necessary for
the current many-parameter loss. No timing, retraining or production change.
Relation: time-jvp-structure.


## 2026-10-26 — Benchmark local AD with matched active residual counts

Decision: compare current corrosion graph/time-JVP against local tensor and
joint-uniform-space/time AD at equal active PDE counts, with same model,
initialization, SOAP/GradNorm, nodal IC/BC, data scales and precision. Measure
FP32/64 separately; include sampling dispatch in synchronized update timings,
report halo overhead, compile and isolated residual timing. Local signs follow
the existing verified local PDE; direct stable-q Laplacian is independently
checked against the mixture chain rule. Reject claiming equal physics/reference
accuracy from this throughput study or assuming random pairing forbids JVP.
No production/default change, full convergence experiment or Git operation.
Relation: local-ad-performance.


## 2026-10-26 — Preserve time JVP in the local tensor control

Decision: local tensor sampling uses the same batched time JVP principle as
current nonlocal training, with AD only replacing the spatial operator. Joint
space/time sampling uses per-field time grad as requested; its time-only JVP
control verifies alternative differentiation remains valid. Reason: needlessly
using separate reverse time sweeps in the shared-time local control would conflate
spatial locality and avoidable time-AD overhead. Updated independent float64
manufactured/mixture/data/mixed-gradient preflight passes. Relation: local-ad-performance.


## 2026-10-26 — Diagnose the unexpectedly large graph/local throughput gap

FP32 graph229.3ms/update versus local tensor12.0ms (~19x), both same active
PDE/data counts and validated AD. Decision: after all six serial training-step
workers finish, add isolated graph-action/edge-action kernel controls under
production deterministic=true and ordinary compiler policy, same shapes/values
and independent SciPy checks. Reason: halo overhead alone does not establish
the cause; scatter determinism may contribute and needs direct measurement.
This is a read-only microbenchmark, not a training-policy change or a claim of
ordinary-policy reproducibility/whole-step performance. Relation: local-ad-performance.


## 2026-10-26 — Measure ordinary full updates before extrapolating kernel gains

Isolated kernels validate against SciPy: production deterministic graph
aggregation~38ms versus ordinary~0.17ms for the actual padded batch, both
precisions. Decision: add two serial ordinary-policy graph full-step workers
(FP32/64), same125-update protocol, after all main/operator workers end.
Reason: kernel policy explains a major PDE-forward cost but is not itself a
whole-step acceleration measurement. Preserve original default deterministic
policy and do not claim ordinary-policy training reproducibility or equal L2.
Relation: local-ad-performance.


## 2026-10-26 — Separate deterministic graph bottleneck from local-AD cost

Decision: close the throughput study with defaults unchanged. All12 serial
workers exit0. At equal active PDE counts and shared network/data/SOAP, FP32
current graph/local tensor/local joint means229.31/11.98/16.12ms; FP64
266.11/31.32/47.77ms. Isolated deterministic graph actions~38ms versus ordinary
~0.17ms, independently correct against SciPy. Actual ordinary-policy graph
updates12.49/35.13ms confirm a major compiler-policy-sensitive graph bottleneck;
ordinary graph and local tensor are close. Joint sampling is slower at equal
count here; time grad and JVP remain both valid. Reject explaining the large
default-policy gap by AD mode or equations alone, extrapolating kernel ratios
into training speed, claiming equal local accuracy/boundaries or promoting
ordinary-policy long-run stability from125-step timing runs. Archive source/raw
records/plots; no production/config/reference/Git history changes. Potential
next work is deterministic aggregation optimization or separately matched local
accuracy experiments. Relation: local-ad-performance.


## 2026-10-26 — Distinguish nonlocal structural value from untested PINN gains

Decision: identify defensible benefits as lower spatial regularity demands for
bounded integrable kernels, explicit reciprocal pair/energy structure, field-only
spatial-operator interfaces and finite-range physical modeling. Independently
verify actual reference graph symmetry/nonnegative weights, constant nullspace,
pair energy and internal flux cancellation. Treat bounded high-frequency
amplification as mathematical structure and improved optimizer conditioning as
an untested hypothesis. Reject claims that current nonlocal PINNs are proven
more accurate/stable, automatically conserve mass under Dirichlet reservoirs,
have fully corrected AC row sums, or necessarily outperform a local target
after finite-delta/quadrature/boundary bias. Du/Yang2016 and primary nPINN/PDDO
references inform scope; external formulations are not transferred as proof of
corrosion performance. No training/default/production/Git change.
Relation: nonlocal-advantages.


## 2026-10-26 — Complete local boundary/reference before full L2 controls

Decision: run four5000-step FP32/seed42 cold starts (default graph, ordinary
graph, local tensor, local joint) with shared initialization/data/scales/SOAP.
Local reference and PINN explicitly impose natural phi_n=q_n=0 on non-mouth
bottom, traceable to existing FEM weak form; do not rank a missing-BC local
benchmark against graph reference. Use independently refined local MOL/BDF,
retain graph reference and measure model-reference differences separately.
Extend canonical train.py research options without promoting new defaults;
ordinary compiler-policy L2 remains an experimental full-run control.
Relation: local-ad-full-training.


## 2026-10-26 — Retain measured local reference uncertainty

Decision: retain all four independent local MOL solves and explicitly qualify
local accuracy against the401x201 FD reference. Temporal201-grid refinement
changes fields by at most2.75e-9, but201->401 terminal phi/c differences remain
0.01417/0.01681 (101->201:0.02886/0.03423). Spatial convergence below1e-3 is
false and recorded as such. Reject calling this a spatially converged continuum
truth or using sub-percent local errors to rank methods. Full5000-update runs
remain informative for training failure/success and policy controls; report
reference-model bias and refinement separately. No extrapolated or silently
corrected reference. Relation: local-ad-full-training.


## 2026-10-26 — Keep graph default after four full accuracy controls

Decision: keep deterministic nonlocal FP32 defaults. All four paired seed42
cold starts finish5000 updates/50s with identical initial arrays. Finalphi/c:
default0.008835/0.010426; ordinary0.020680/0.024565; local tensor0.346112/0.373221;
local joint0.411813/0.425739 against own-model references. Ordinary is much
faster but worsens final/late field errors, while improving q/Dq; no universal
accuracy regression or robustness guarantee follows. Local inherited scales/
SOAP plus six-loss no-flux objective fail this budget; reject claiming intrinsic
nonlocal superiority from one seed/different boundary objectives, or blaming
34–43% field error on1.4–1.7% reference refinement. Retain explicit research
presets, separate common-reference scores, cache-dependent observed timings,
all curves and independent CPU reload/transport audit. Relation: local-ad-full-training.


## 2026-10-26 — Explain policy effects as lowering plus training sensitivity

Decision: separate execution determinism, single-operation numerical accuracy
and trained-model L2. New frozen JAX/jaxlib0.10.1 controls with3032 edges show
deterministic scatter lowering to a3032-iteration while; ordinary retains scatter.
Ten repeats are exact for deterministic forward/input gradient, versus relative
variation6.47e-8/6.07e-8 ordinary. Existing SciPy comparisons give O(1e-8) errors
for both. Full-run first loss/weight vectors differ only1.47e-7/2.96e-7 relative,
but weight vectors differ44% at step200. This supports floating-point perturbation
and sensitive training paths; reject treating0.884% versus2.068% finalphi as a
guaranteed deterministic accuracy benefit, or attributing amplification uniquely
to SOAP/GradNorm/scatter without isolation. Fixed-neighbor deterministic forward
and transpose aggregation is a potential performance direction, not implemented
or promised numerically identical. No training/default/Git change.
Relation: compiler-policy-explanation.


## 2026-10-26 — Test ordinary FP64 without combining separate benefits by assumption

Decision: complete one ordinary-policy FP64 seed42 cold start at5000 updates/50s,
same common FP32 inputs promoted exactly and same stored graph/scales/SOAP.
Reuse three completed policy/precision controls. Reason: ordinary FP64 throughput
is measured (~35ms/update), but deterministic FP64 accuracy does not establish
ordinary FP64 accuracy. Reject inferring additive speed/accuracy benefits or
promoting defaults before the actual full-run/late-window/transport audit.
No extra seeds, mathematical changes or Git operation. Relation: ordinary-fp64-accuracy.


## 2026-10-26 — Retain ordinary FP64 as a promising, nonuniform one-seed control

Decision: keep defaults unchanged after the completed ordinary FP64 control.
5000-update/50s finalphi/c0.00249850/0.00294446, wall196.5s vsdefault1179.8s:
this realization is faster with lower final and median field errors. Initial
values match all four exactly; CPU reload/dtype/config/source/transport checks
pass. However, latephi max0.014885 and mean0.006661 exceed default0.008835/
0.006348; late Dq spike18.665 is much worse than default max1.915. Final q/Dq
improve versus default but regress versus deterministic FP64. Reject claiming
uniform stability/transport/cross-seed superiority or a fair fresh-cache compile
speedup. Archive complete curves and direct checkpoint; no extra optimization,
seed trials, numerical/default or Git history changes. Relation: ordinary-fp64-accuracy.


## 2026-10-26 — Audit each case's actual policy before generalizing the slowdown

Decision: measure canonical electropolish and ic_latent melting FP32 workloads
under both policies with identical initial/data/graph arrays and production step
functions,125 updates (50 warm-up/75 synchronized measured), plus frozen graph
forward/input-gradient/HLO controls and independent numerical checks. Electropolish
default adapter enforces determinism; melting entry inherits environment (currently
unset), so distinguish current default behavior from artificially forced policy.
Inspect elasticity/corrosion1d statically; do not silently repair missing1d default
train_pinn.py or choose a different physical regime. No full accuracy cohort,
production/default/physics/Git change. Relation: phasefield-gpu-policy-audit.


## 2026-10-26 — Distinguish an enforced KKS bottleneck from inherited melting policy

Decision: close the other-case audit with defaults and numerical code unchanged.
All four serial FP32 workers complete125 updates,50 warm-up/75 measured with
identical complete pool/initial/time arrays. Electropolish197.73/10.98ms and
melting468.26/26.62ms deterministic/ordinary (~18.0x/~17.6x). Current optimized
HLO shows3032-edge forward/gradient loops for electropolish and11929-edge
forward/three-gradient loops for melting; independent frozen forward/transpose
errors stay below3e-7. Electropolish adapter enforces deterministic default;
melting inherits environment and already uses ordinary policy when unset.
Reject saying melting is necessarily slow by default, inferring equal final L2,
transferring measured ratios to elasticity/1D, or automatically choosing a1D
physical regime to repair its missing default config. Document explicit options,
separate compilation/steady timing and preserve all raw evidence.
Relation: phasefield-gpu-policy-audit.


## 2026-10-26 — Validate ordinary defaults against complete field trajectories

Decision: run four ordinary electropolish controls (FP32/64 x seeds42/2026),
ordinary FP64 corrosion2026 and ordinary FP32 melting42 before selecting
canonical defaults. Existing42/2026 controls are reused. Preserve the established
cross-seed field-reliability criterion alongside final/late L2 and throughput;
do not choose a seed or declare the fastest short benchmark numerically optimal.
Centralize policy parsing in training.runtime, keep explicit conflict rejection
and unrelated flags, and add ordinary policy explicitly to melting before any
backend/filesystem work. This makes its existing ordinary behavior explicit;
KKS candidate runs use explicit overrides while canonical promotion awaits data.
Historical checkpoints still load using their physical/architecture templates;
no saved metadata/artifact path is rewritten or in-place resume promised.
Relation: ordinary-policy-defaults.


## 2026-10-26 — Select ordinary precision per case from complete controls

Decision: canonical corrosion uses ordinary FP64; electropolish ordinary FP32;
melting explicitly ordinary FP32. All six predeclared5000-update jobs finish;
independent CPU reloads, exact paired initial values, allowed-config/reference/
dtype/history/final-checkpoint/topology checks pass. Corrosion42/2026 phi/c
0.002499/0.002944 and0.006833/0.008077 improve final fields versus deterministic
FP32; worst late median0.005004 versus0.009514. Late maxima/Dq spikes remain
worse, so selection is a speed/field-accuracy compromise, not uniform stability.
Electro ordinary FP3242/2026 phi0.004757/0.003399 rescues historical42 failure;
ordinary FP64 still fails42(phi0.299757), reject universal precision promotion.
Melting explicit ordinary full-grid phi3.9053e-5 agrees with independent CPU.
Keep physical models/references/data/losses/scales/SOAP/horizons unchanged;
seed is run provenance. Preserve historical local FP32 deterministic and
graph-ordinary FP32 research presets explicitly so default changes do not alter
those controls. Retain deterministic override with conflict validation, direct
old loading and fresh run paths. No Git history operation.
Relation: ordinary-policy-defaults.


## 2026-10-26 — Close validated per-case ordinary defaults

Decision: finish promotion after six full GPU jobs,10KKS and1full-grid melting
CPU reloads,11focused tests,7affected policy-parser checks and2actual canonical
GPU starts. Shared parser additionally rejects a bare deterministic Boolean
flag in ordinary mode; empty-flag numerical behavior of completed runs remains
unchanged. Current-vs-saved selected defaults match numerically; only run name,
checkpoint cadence and optional melting evaluation reference differ. Preserve
historical FP32 ordinary graph and deterministic local research presets, prior
default/index records and old artifact paths. Archive all failures/late spikes
alongside selected results; no additional seed search or global-optimum claim.
README/index/memory synchronized; task closed, no workers or Git operation.
Relation: ordinary-policy-defaults.


## 2026-10-26 — Recommend phase-field benchmarks and matched-density two-phase flow

Decision: recommendations only; first scalar extension is periodic2D CH spinodal
decomposition, while preferred first coupled-flow case is equal-density/viscosity
CHNS elliptical-droplet relaxation without gravity. Primary PFHub1–4 and
Jacqmin1999 / Colli-Frigeri-Grasselli2011 / Zeng et al2023 sources support models.
Existing scalar negative-Laplacian machinery covers diffusion/chemical potential;
flow requires gradient/divergence, pressure gauge and compatible conservative
transport/capillarity. Distinguish local-model nonlocal derivative approximation
from a native nonlocal interaction-energy model. Do not claim arbitrary operator
replacement preserves mass/energy or removes actual CHNS training stiffness.
Reject starting with high density-ratio rising bubbles, unvalidated contact lines
or presuming full-local AD must use fourth derivatives (mixed mu lowers order).
No case implemented, train started, default/reference/physics changed or Git
history operation. Relation: phasefield-case-recommendations.


## 2026-10-26 — Use Qiu2022 as a checked local-AD baseline, include later mixed form

Decision: attached35-page Qiu et al PF-PINNs manuscript is a useful local CHNS
reference: four outputs(u,v,p,C), AD including fourth-order CH, sequential time
windows, material-coefficient clipping only, PDE+IC/BC forward losses. Confirm
two benchmarks: prescribed reversed vortex, then coupled1000:1 rising bubble.
Treat reported u/v errors5.55–15.12%/3.56–7.92%, ~1.12% area drift and published
reference comparisons as evidence, not sub-percent field accuracy or exact
conservation. Rendered pages7/14 confirm potential/initial-condition formula
inconsistencies; no silent correction or assumption about actual author code.
Chemical-potential scale, phase/flux BCs, coordinates/gravity and clipping
derivative compatibility require explicit resolution before implementation.
Same-group2022 MIM follow-up already outputs chemical potential, so include
AD mixed formulation as the efficient comparator for nonlocal mixed form.
Prefer reversed-vortex pilot before full CHNS; keep physical reference/model/
windowing/optimizer/budget fixed between derivative methods. No training,
default, PDE/code modification or Git history operation.
Relation: two-phase-pinn-paper-review.


## 2026-10-26 — Publish prior results before developing the simple CH transport pilot

Decision: user explicitly authorized commit/push then dev development. Prior
results committed05780d4; regular main merge21fe6d9 pushed origin/main; switched
back to clean dev before new-case changes. Generated archives only had whitespace
normalization needed for staged diff check;48Python AST/65JSON/314directory
checks pass, existing numerical validations retained without unnecessary rerun.
First example is periodic2D CH transport by constant prescribed velocity, with
explicit pilot data and mixed(C,q) outputs, not a silent repair/reproduction of
Qiu's unspecified wall/flux/initial formulas or full high-density CHNS. Simple
periodic IC-only hard condition introduces no prescribed future motion. Compare
same model/initial network/optimizer/points with spatial AD versus periodic
finite-horizon negative Laplacian. Normalize discrete isotropic kernel moment
(sum w*z_x^2=sum w*z_y^2=2), record this derivative approximation choice and
validate positivity/nullspace/Fourier consistency. Independent Fourier IMEX
reference and graph/local refinements distinguish errors. No new-case commit
or publication planned automatically; develop on dev.
Relation: twophase-transport-pilot.


## 2026-10-26 — Accept the end-to-end prescribed-flow pilot without an accuracy-superiority claim

Decision: close first periodic CH route after both predeclared5000update runs and
CPU checkpoint reloads. Mixed nonlocal/AD own-target terminalphi0.002297/0.005121,
trainer wall66.7/91.1s, observed full-step2.16/3.18ms excluding sampling/eval;
initial models byte-equal and configs differ only method/name. Independent
reference time refinement<8.3e-8, local spatial refinement<2.1e-11; graph/local
terminal discrepancy0.008198. Against common local target nonlocal0.008542
is worse thanAD0.005121, so reject claiming intrinsic accuracy superiority.
Area drifts0.264%/0.897%, energy decreases at21saved times; not exact learned
conservation or statistical robustness. Phase excursions also occur in refined
reference and are shown without clipping. Keep this case explicitly prescribed
flow/hybrid differentiation, not full two-phase NS or a Qiu reproduction.
Four numerical checks, strengthened manufactured AD/nonlocal residual check,
actual startup and source/config/initial/reference/reload checks pass.
Prior snapshot main21fe6d9 remains published; new development remains on dev
uncommitted for review. Relation: twophase-transport-pilot.


## 2026-10-26 — Add an explicit periodic reversed-vortex deformation control

Decision: preserve constant-flow train_base and old reference identity; introduce
train_vortex with explicit structured velocity in place of the constant vector.
This discriminated union keeps existing serialized configs exact, without hidden
required defaults. Use Qiu Eq23/24 velocity U0=2,T0=2 on periodic unit square,
but declare own periodic rounded-droplet IC, epsilon0.02,M0.0001 and T=2.
Variable advection is conservative Fourier flux divergence, explicitly extrapolated
with nonlinear CH in BDF2; only biharmonic diffusion stays implicit. Independently
check reference time/grid refinement and mass. Strain supplies energy, so reject
using monotone phase-field energy or exact return to IC as acceptance conditions.
Compare mixed AD/nonlocal under same model/initial draws/5000updates before any
accuracy claim. No coupled NS or exact paper reproduction claim; no Git operation.
Relation: twophase-vortex-pilot.


## 2026-10-26 — Record cross-backend replay roundoff explicitly for vortex audit

Decision: CPU audit reports per-field replay max-absolute/relative-L2 differences
and uses an explicit5e-6 FP32 tolerance (FP64 stays1e-10). Initial3e-6 check
fails at one nonlocal phase value3.0398e-6; full two-model diagnostic finds max
3.3007e-6. Frozen GPU replay matches both stored phi/q arrays exactly; CPU FP32
relative phase differences<4.08e-7 and promoted FP64 inference also stays within
8e-6 of saved fields. Evidence supports backend/precision rounding rather than
wrong checkpoints; no model/data/training or source changes to the finished
cohort. Reject silently ignoring replay errors or modifying saved predictions.
Only evaluator validation/reporting changes after training, recorded in task.
Relation: twophase-vortex-pilot.


## 2026-10-26 — Accept the deformation route with explicit accuracy limits

Decision: both prescribed-vortex5000-update controls learn crescent deformation
and reverse-return. Common local-target phi L2 at t1/t2 is nonlocal0.05479/0.07889
versus mixedAD0.07463/0.10186. Own-target nonlocal terminal0.08410 remains separate
from graph/local reference gap0.01168. Nonlocal compiled update3.30ms versus10.31ms,
trainer76.85/136.54s including JIT/eval, but soft-area drift3.37% is worse than
AD2.90%. Reject all-metric/global/stability claims or declaring high accuracy:
interface-band phi L2 remains34.3%/37.4%. Keep constant-flow base default; retain
new vortex preset as an explicit harder experiment. Checkpoint CPU audit/frozen
GPU parity, exact paired inputs, independent reference refinement and7focused
tests support route correctness. Source/results/scripts/plots archived; no new
training, full NS, Git history operation or default promotion.
Relation: twophase-vortex-pilot.


## 2026-10-26 — Test bounded inverse-Jacobian preconditioning on vortex CH

Decision: user requests melting residual idea for sharper/more accurate vortex
interfaces. Strict phi=tanh(u) excludes verified CH excursions (local min-1.09837,
graph-1.06899), and Lq does not factor J=1-phi^2. Preserve physical network/IC/PDE/
reference and use explicit positive bounded weight w=sqrt(1+eta²)/sqrt(eta²+
min((1-phi²)²,1)), eta0.1, range[1,10.0499]. This empirical optimization norm
recovers inverse-J inside(-1,1) away from endpoints as eta->0; its floor prevents
downweighting large excursions, cap avoids unbounded bulk stiffness. Keep full
AD of the weight; no exact latent-map/cancellation or interface-weight claim.
Compare three same-initialization5000-update arms: original, phase transport only,
both mixed residuals. Original configs without the optional explicit residual
record retain their original schema/behavior; new preset requires mode/eta.
Reject changing CH to enforce a maximum principle or conflating output mapping
with residual preconditioning. No Git operation or default promotion planned.
Relation: twophase-vortex-residual.


## 2026-10-26 — Separate CH phase representation from exact inverse-map residual scaling

Decision: first3 bounded-weight controls finish; both transformed arms worsen
interface/phase/mass metrics. Before judging melting's actual latent method,
add3 same-budget controls with an overshoot-compatible bijection f(u)=tanh(u)+
alpha*u,alpha0.1. Unlike strict tanh, f covers all real phase values and f'>=alpha.
Compute u0=f^-1(phi0) by8 fixed Newton steps (independently check value/implicit
AD); use phi=phi0+tanh(u0+s)-tanh(u0)+alpha*s, s=(t/T)N. This guarantees the
same numerical IC exactly and encodes no subsequent motion. The phase map is
monotone unbounded; chemical potential stays an independent output. Test
original/transport/both inverse-map residuals, w=(1+alpha)/f'(u); positive
bounded w is the exact inverse-map Jacobian up to constant normalization. No
claim Lq/reaction automatically cancels. Preserve physics/reference/architecture/
random parameters/5000steps and compare map-only against transformed map arms.
Stage1 source snapshot is frozen/verified before these changes. No default/Git
operation. Relation: twophase-vortex-residual.


## 2026-10-26 — Keep vortex map-only interface gain separate from residual-scaling tradeoff

Decision: all6 predeclared5000update seed42 controls/replays complete. Physical-
field bounded inverse weights worsen common-local phi from0.07997 to0.21941/
0.27171. Unbounded leaky-tanh map with ORIGINAL residual improves phi to0.04192,
common-local band0.30327->0.16045, width proxy error48.4%->8.57%, contour mean
0.004804->0.002797, but area drift worsens2.74%->4.29%. Exact inverse-map BOTH
residuals slightly improve globalphi0.04019, qRMS0.05488 and area2.07%, while
worsening band0.17455, width17.77% and contour0.004478. Do not attribute map-only
gain to residual transformation, claim all-metric dominance or robust superiority
from one ordinary-FP32 pair. Keep both controls and negative results; sharper
interface experimental setting is latent config with mode=original, final5000.
Established/canonical defaults unchanged.12focused tests,6CPU replays, same
initial parameter bytes/reference and stage-frozen sources pass; original model
still reloads with new static-only fields. Sources/results/curves/fields archived,
6new runs registered. No Git history operation or further workers.
Relation: twophase-vortex-residual.


## 2026-10-27 — Classify inverse-map residual scaling as restricted nonlinear preconditioning

Decision: answer the user's generalization question with S(z)=W(z)R(G(z)),
separating state-coordinate/right transformation, nonlinear left residual norm
and parameter-space optimizer preconditioning. B=DG is distinct from full PDE
Jacobian A and neural parameter Jacobian. Scalar inverse-g' normalizes time;
for mixed CH G=(g(u),v), full map inverse is diag(1/g',1), while scaling chemical
row too is an additional block-norm choice. Preserve both existing research modes;
clarify terminology without changing code or formulas. At roots D S=W*A*B;
when square W=B^-1 this is a similarity, not a general conditioning/stiffness
improvement theorem. Invertible weights preserve roots but finite least-squares
solutions and physical-field errors change. Propose coupling/operator/target-error
metrics as broader directions, with constraints and no universal accuracy claims.
Primary Glasner2001/PETSc sources checked; independent NumPy derivative/Newton/
conditioning/least-squares identities pass. No new training/default/PDE/Git change.
Relation: residual-preconditioning-theory.


## 2026-10-27 — Treat residual-preconditioned PINN loss as established prior art

Decision: the explicit literature search finds direct prior art, including
Liu2024 Eq20 ||P^-1(Au_theta-b)||² and Song2025 PDE-Jacobian/ILU residual
preconditioning. Earlier FEINN2023 applies inverse operators to weak residuals;
Wen2026 neural-operator preprint includes Allen–Cahn, multigrid and block norms.
Do not claim novelty for placing preconditioning in PINN loss, general nonlinear
extension, generic block/spatial treatment or phase-field application alone.
Distinguish inverse scalar output-map derivative from full PDE-state Jacobian
and parameter preconditioning. Narrow nonlocal/conserved phase-field metrics,
cost/error tradeoffs and map-based analysis need further targeted prior-art
review and controlled evidence; search absence does not prove novelty. Reject
renaming standard residual weights as a new general framework or presenting
recent preprints as confirmed peer-reviewed publications. Primary formulas,
dates and scopes are recorded in the archived report. No numerical, default,
reference or Git-history changes.
Relation: pinn-residual-preconditioning-literature.


## 2026-10-27 — Separate convexified-chemical phase mapping from CH block preconditioning

Decision: target the user's approximately1% overall phi L2 with explicit controls.
Replace the heuristic leaky map experimentally by u=phi+phi³=F'(phi)+2phi,
F=(phi²-1)²/4; derivative1+3phi²>=1 yields an unbounded analytic inverse
g(u)=2/sqrt(3)*sinh(asinh(3sqrt(3)u/2)/3). Preserve exact IC via differences.
This convexified chemical coordinate is an independently derived trial mapping,
not claimed to be a published optimal representation. Separately freeze bulk
F''(+-1)=2 and temporal scale tau to form A_tau=[[1/tau,ML],[-(2+eps²L),I]].
Its Fourier block inverse gives zphi=(rphi-ML*rq)/(1/tau+ML(2+eps²L)),
zq=rq+(2+eps²L)zphi. Optimize norm(zphi/tau,zq), with explicit positive tau;
this normalizes temporal units while preserving roots/zero mode. It omits
advection and variable curvature, so no exact nonlinear/time inverse claim.
Use literature-inspired frozen Jacobian, not inverse output-map weights.
Check dense inversion/spectral operator equivalence and parameter gradients
before cold-start controls. Preserve old schemas/checkpoints/physics/reference,
retain all negative results and use paired budgets/initial parameters. Common-
local terminal reference bias~1.17% is reported separately; no data supervision,
reference replacement, default promotion or Git operation.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Add explicit PDE-only deterministic L-BFGS refinement controls

Decision: first5000-step original/cubic runs remain materially underconverged
while the frozen Schur metric alone does not improve them. Do not claim a
representation or preconditioning success. Freeze stage1 numerical sources
before implementing an optional second optimizer stage through train.py. Use
SOAP5000 followed by explicit full-grid midpoint-time L-BFGS (SciPy), no field
reference targets, with convergence/line-search status and function-evaluation
budget recorded. Use FP64 for this refinement cohort to avoid FP32 line-search
resolution, and clearly separate its budget/precision from5000-step controls.
Retain original/cubic/Schur comparisons so any refinement gain is not attributed
to the map alone. Evaluate unchanged21 reference times, distinct from the fixed
midpoint training times; choose final iterates, not best reference checkpoints.
No default/Git change.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Repair trainable integer periodic frequencies before further accuracy claims

Decision: actual checkpoint audit discovers PhaseNetwork.modes is an inexact
Equinox parameter, so SOAP changes integer periodic modes. Historical mapped
original stores[0.76716584,1.8836843,2.9716012]; edge field differences confirm
periodicity is not exact. This is an implementation defect against the declared
periodic formulation, not a new boundary model. Stop parameter gradients through
these fixed feature modes in raw(), preserving array leaves/dtypes/values so old
checkpoint inference and spatial/time derivatives retain their saved values.
Do not silently round old modes, overwrite checkpoints or present historical
runs as verified hard-periodic solutions. Cold starts retain exact integer modes.
Test mode gradients, optimizer updates and opposing-edge values/derivatives.
Finish/freeze the four pre-fix controls and disclose the limitation; new controls
are a distinct fixed-frequency cohort. Shared learnable FourierEmbedding remains
unchanged: only case-local integer modes must stay fixed. L-BFGS parameter
partition must likewise exclude or have zero derivatives on this leaf.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Test causal space-time block inverse and higher spatial-feature resolution

Decision: fixed-periodic FP64 refinement does not yet reach1%; distinguish
representation limitations from the pointwise pseudo-time metric. Preserve
completed/running refinement source snapshots. Add a causal lower-bidiagonal
backward-Euler approximation of the frozen mixed CH Jacobian across sorted
training times: zphi_i=(zphi_(i-1)+dt_i*(rphi_i-ML*rq_i))/(1+dt_i*ML*B),
zq_i=rq_i+B*zphi_i, B=2+eps²L, zphi_0=0. This inverse is exact for that
discrete frozen block system and approximates PDE error propagation, omitting
advection/variable curvature; it changes only the residual norm. Normalize
phase by explicit terminal time, retain constant spatial mode, test against
an independent full space-time dense solve and full parameter finite differences.
Positive distinct time samples use explicit open-stratified sampling; fixed
midpoints are used in refinement, not reference fields. Separately increase
fixed integer spatial modes3->8/width64->96 to resolve thin-interface corrections,
with original residual control. Report architecture/dtype/budget changes rather
than attributing them to scalar mapping or preconditioning. No physics/reference/
canonical default/Git change.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Add exact grid-mass projection and initial-PDE collocation controls

Decision: the resolved raw-loss run develops~24% soft-area drift and~41%
terminal L2, supporting an optimization/initial-transient failure rather than
a monotone capacity benefit. Preserve this negative control. Add explicit
optional phase_mass=exact_grid_mean: subtract the mean of predicted phase minus
known initial phase on the fixed training grid. This is the orthogonal projector
onto the conserved-mass affine space, adds no trajectory/reference prior and
permits CH overshoots. Differentiate its time-dependent mean in JVP; its spatial
query derivative is zero since the quadrature grid is fixed. All training/eval/
checkpoint audit paths must use the same physical field wrapper. Also optionally
collocate the ORIGINAL PDE at t=0 via separately logged initial phase/chemical
loss terms, avoiding a sampled initial transient bypass. Compare original and
causal residual metrics on the previous64unit/3mode cubic representation, with
identical mass/anchor constraints/budgets. These controls change training beyond
a scalar mapping; do not attribute any accuracy gain solely to preconditioning.
No default, physics/reference/history change.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Align periodic conservative advection with nodal nonlocal residuals

Decision: checkpoint diagnostics show large AD versus nodal spectral-flux
advection discrepancies: refined cubic RMS.2551; failed resolved SOAP model
.9263, with AD mean advection up to.11436 despite exact periodic frequencies.
The latter's full-time AD phase residual RMS.15065 versus spectral residual
.94098 supports a collocation/derivative inconsistency, not proof of a unique
cause. Add explicit advection=spectral_flux: FFT divergence of v*phi, using
zero Nyquist first-derivative multipliers on the even periodic grid. This
represents the conservative derivative of the interpolated nodal flux, removes
independently adjustable AD point slopes and annihilates the constant mode
exactly to roundoff. Continuous equivalence follows div(v)=0; finite-grid
advection differs intentionally from the legacy hybrid. Existing independent
NumPy/SciPy reference already uses this conservative spectral flux; no data or
reference change is needed. New explicit presets compare original/causal metrics
with identical cubic coordinate, exact grid mass, initial-PDE anchor and budget.
Verify manufactured analytic flux, discrete mean, residual/parameter gradients
before runs. Keep the legacy AD path/default and all failed controls. No claim
that a changed spatial discretization is merely a scalar residual scaling.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Prioritize general consistency and low complexity after user steering

Decision: user explicitly relaxes the1% target and requests general rather than
overdesigned optimization. Finish existing controls, then compare additive,
cubic and causal-cubic using the SAME conservative spectral flux, exact grid
mass,64unit architecture,SOAP5000+LBFGS1000 and reference. Omit the proposed
extra t=0 PDE weight from these presets, retaining it only as an explicitly
tested optional research control. This makes the main comparison about
discretization consistency/conservation, representation and residual metric
without more hand-designed weights. Recommend the simplest measured winner;
do not add new problem-specific maps or optimize seeds/checkpoints. Distinguish
matched nonlocal and common-local errors and report negative experiments.
Tool review quota interruption has recovered; no safety rejection or bypass.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Check initial-time PDE collocation as a sampling-only improvement

Decision: consistent cubic final errors are highest just after initialization
(matched3.64–4.12% at t.1–.3 versus2.54% terminal), while current uniform
interior samples never include t=0. Add one optional explicit
sample.include_initial_time=True that concatenates t=0 to the PDE collocation
times in both SOAP and L-BFGS loss evaluation, with the SAME equal per-time
mean and no new loss weight or reference data. This is ordinary PDE endpoint
collocation, distinct from hard prescribing future dynamics. Reject combining
this zero interval with the experimental causal inverse, which requires strictly
positive times. Compare a final same-budget conserved-cubic cold start with
and without this one initial PDE point, then confirm the selected simple preset
on a predeclared independent seed2026. Retain earlier initial_pde_weight as a
separate research option; do not combine both forms of initial collocation.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Retain simple original residual and test optimizer convergence budget

Decision: equal-budget consistent additive/cubic/causal gives local pooled
3.23485%/2.84283%/25.17413%, terminal3.06985%/2.34319%/26.81794%. Extra
initial PDE sampling gives2.82532% pooled but worsens terminal2.53405% and q;
do not adopt this small mixed result. The selected simple candidate uses cubic
coordinate, ORIGINAL residual, conservative nodal flux and exact grid mass.
Its L-BFGS is still improving at the1000 iteration limit, so the final accuracy
check changes ONLY the explicit optimizer budget to3000 L-BFGS/5000 function
evaluations after the unchanged5000 SOAP. Predeclare seed42 and independent2026
cold starts, same strategy; no seed tuning, new mapping/weights or reference
change. This tests ordinary optimizer convergence rather than overdesigning
preconditioning. Report added compute separately and keep all shorter controls.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Reject longer refinement after residual/L2 divergence

Decision:3000-LBFGS controls lower training losses to.000519/.000410 but
common-local pooled L2 ends3.24048%/6.33613% for seeds42/2026. More optimizer
iterations are not a reliable accuracy improvement under finite temporal
collocation. Keep original1000-iteration refinement as the simpler recommendation;
no further model/preconditioner design. Because the2026 short-budget intermediate
was only logged, run one actual seed2026 cold start of train_vortex_conserved
(5000SOAP+1000LBFGS) to save/audit the recommended final model independently.
Final long-run history at step6000 is3.40366% pooled but is not a saved1000-
refinement checkpoint. Do not present the long final as short-budget validation
or select unsaved reference-minimum epochs. All negative long runs retained.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Remove unused initial-PDE weighting option before completion

Decision: the main comparison intentionally never enabled initial_pde_weight;
the tested endpoint-sampling flag provides the needed initial-time ablation
without extra weights. Remove the unused weighted-loss option and its docs/
validation to keep the solver interface simpler. All16 actual training configs
omit that field, so their physical residuals, predictions and checkpoints are
unchanged; frozen run sources remain preserved. Retain the numerical mass/time-
derivative/full-gradient test with the actual3-part loss, and retain endpoint
sampling's sharp-transient test. No additional training/model design.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Recommend simple conserved cubic original-residual vortex preset

Decision: all16 controlled cold starts and independent short-budget2026 final
checkpoint are complete. Recommend train_vortex_conserved.py via train.py:
convexified-chemical inverse cubic, original PDE residual, conservative Fourier
flux consistent with nodal L, exact grid mass and fixed integer periodic modes;
FP64/ordinary,SOAP5000+LBFGS1000. Common-local pooled phi2.84283%/2.90598%,
terminal2.34319%/2.55726%; band~12.8%, so1% is not achieved. Prefer the modest
controlled representation gain plus physical consistency; reject Schur/causal
metrics, larger AD-hybrid network, extra initial-time point and3000refinement
as default recommendations because measured tradeoffs/failures do not justify
added complexity. Long residual decreases accompany worse L2; no universal
conditioning/generalization claim. All16 frozen GPU predictions match exactly,
CPU replay passes explicit tolerances, initial arrays and12post-fix periodic
models pass.21distinct focused checks/17config identities verified; reference
unchanged, source caveats and all negatives archived. User-relaxed general/simple
objective addressed; further work would be a separately scoped investigation.
No Git operation, path migration, other-example default promotion or workers.
Relation: twophase-operator-preconditioning.


## 2026-10-27 — Match latest local AD and nonlocal vortex training

Decision: the user requests local accuracy and both training times with other
schemes held equal. Run a fresh seed42 serial pair of train_vortex_conserved
and an inherited local control changing only nl.method. Keep conservative nodal
spectral flux in BOTH arms, exact grid-mass/time differentiation, cubic map,
initialization, samples, FP64 ordinary and SOAP5000+L-BFGS1000 unchanged. Local
negative Laplacians are AD Hessian traces of the provisional point network:
the full-grid mass shift is spatially constant, so its spatial Hessian is zero.
Compare both against the same converged local reference, and native references
separately. Reject comparing historical local controls with newer nonlocal
schemes or calling spectral advection all-AD. Include JIT/evaluation in complete
timings and distinguish first/steady SOAP and L-BFGS costs; one pair does not
establish seed robustness. No default/reference/Git change.
Relation: twophase-matched-local-comparison.


## 2026-10-27 — Retain fresh nonlocal outcome in matched timing/accuracy pair

Decision: fresh recommended nonlocal seed42 gives common-local pooled3.77757%
/terminal3.26634%, trainer211.153s (external217.424s), versus historical2.84283%
/2.34319%. Direct checks show identical config except run name, identical
initial checkpoint bytes and identical first loss10.29859750798121; histories
already differ at step100. Saved source changes are only inactive endpoint/
removed-anchor branches and validation/metadata for this config. Ordinary GPU
compilation and adaptive training do not promise identical trajectories; this
comparison does not isolate a unique numerical cause. Report the fresh result
alongside the fresh local arm, disclose historical variation, and do not replace
it with the more favorable historical number or tune seeds/budget. Same-source
pair remains controlled. No default/reference/history change.
Relation: twophase-matched-local-comparison.


## 2026-10-27 — Complete same-scheme local AD versus nonlocal accuracy/timing pair

Decision: both fresh seed42 runs complete SOAP5000+L-BFGS1000 with identical
initial bytes,36saved sources and all config except method/name. Common-local
pooled/terminal phi: local3.36431%/3.22328%, nonlocal3.77757%/3.26634%.
Trainer wall924.230/211.153s, external931.018/217.424s, compiled SOAP83.1561/
16.7317ms; L-BFGS425.197/83.6103s. Local's pooled error is modestly lower and
terminal nearly equal; nonlocal is4.38x faster by trainer time and4.97x by SOAP
step. Historical same-config nonlocal2.84% means this one pair does not establish
stable accuracy ordering; retain all results rather than choose a favorable run.
Both stages stop at budget, not tolerance; no defaults/reference/budget tuning.
One new manufactured local-Hessian+mass+spectral-flux/gradient test passes;
CPU field replay<=9.99e-15 and GPU<=4.44e-16 under existing1e-10 tolerance,
GPU initialization exact and trained periodic modes/edges pass. Initial audit
mistakenly required exact CPU/GPU random initialization and bitwise ordinary
GPU mass reduction; preserve failed audit logs and correct to same-backend exact
initial reconstruction plus pre-existing FP64 prediction tolerance. No checkpoint
or saved field edit and no numerical gate was loosened from the established
replay contract. Comparison/config/curves/README/index/memory archived.
No Git history operation; no workers/blockers.
Relation: twophase-matched-local-comparison.


## 2026-10-27 — Diagnose same-seed numerical repeatability before larger cohorts

Decision: user explicitly prioritizes same-seed rerun diagnosis, then deciding
full comparison size. Freeze actual recommended initializer/source/time draws;
repeat objective/gradient/full SOAP updates and restart short trajectories.
Compare ordinary and deterministic policy to isolate numerical execution versus
random sampling, without changing physics/default or assuming determinism means
better L2. Inspect nonlocal gather pullback and actual upstream SOAP operations;
report measured differences and amplification without attributing all final L2
variation to one mechanism unless isolated. No long cohort or Git operation.
Relation: twophase-repeatability.


## 2026-10-27 — Use symmetry only as an isolated adjoint diagnostic

Decision: periodic L has L_ij=-w_ij for reciprocal pairs w_ij=w_ji and diagonal
sum_j w_ij, so L^T=L and the exact real-valued reverse pullback is L times
the cotangent. A probe-only custom VJP can replace the gather's scatter-add
transpose by the SAME gather/reduce forward action. Check dot-product identity
and gradient agreement before interpreting repetitions. This changes floating
execution but not the algebraic operator; it is not valid blindly for truncated/
row-normalized/nonsymmetric operators. Do not modify production implementation
or select a new method on the basis of a short repeatability probe. Compare
autodiff and symmetric pullbacks with frozen gradients/SOAP amplification.
Relation: twophase-repeatability.


## 2026-10-27 — Observe FP64 gradient noise amplified by SOAP initialization

Decision: actual fixed-input ordinary GPU probe gives identical losses while
gradients differ max6.94e-18..1.39e-17. SAME frozen gradient repeatedly fed to
SOAP yields exactly equal GG/Q/updates, ruling out random eigensolver variation
for these tested identical inputs. Repeated near-identical gradients instead
change initial GG by~1e-21 and Q byO(1); after feeding an IDENTICAL second
gradient to each state, actual second updates differ25.3–26.5% relative. Thus
Q differences are not only harmless sign/gauge differences. Original JIT
restarts share arrays/times, parameters first differ on update2 and reach32.1%
relative difference by100. Test exact symmetric adjoint/deterministic controls
and inspect covariance spectrum before assigning a general remedy. No long
run or new defaults; causal chain isolated locally, final L2 attribution limited.
Relation: twophase-repeatability.


## 2026-10-27 — Equivalent symmetric pullback removes tested within-process divergence

Decision: probe-only custom pullback L^T*bar=L*bar retains the EXACT forward
operator and loss, replacing scatter accumulation only. Under ordinary policy,
all5frozen gradient evaluations become bitwise equal; two restarted original
JIT100-update trajectories have exactly identical parameters/GG/Q/loss at every
checked milestone, whereas standard pullback diverges from update2. This is a
controlled intervention supporting gather-transpose accumulation as a trigger
for the observed short-path SOAP divergence. Preserve production untouched;
independent-process reproducibility, covariance spectrum, full-run L2 and
performance are separate claims not yet established. Check deterministic policy
on a bounded5-step diagnostic without invoking a long cohort.
Relation: twophase-repeatability.


## 2026-10-27 — Retain cross-process failure and distinguish diagnosis from a fix

Decision: identical-source v2 symmetric-adjoint probes in two independent GPU
processes retain identical initializer/time arrays/frozen loss but first frozen
gradients differ max6.94e-18, GG max2.54e-21, and100-step parameters differ29.7%
relative. Each process's own two restarts remain exactly equal. Thus replacing
nonlocal transpose scatter removes one within-process trigger, not full-process
repeatability. Exact cross-process compiler/kernel source is not isolated;
do not claim a finished reproducibility fix or convert to a production custom
VJP on this evidence. Spectrum independently shows output-weight64x64 Gram
rank2 (62near-null directions); frozen near-identical gradients change actual
second updates25.3–26.5%, while optimizer repeats with an identical frozen
gradient are exact. The measured key amplifier is SOAP's initial weak-direction
basis/coordinate normalization, not new random sampling. Prioritize validating
stable preconditioner initialization/weak-direction handling, then two same-seed
full runs before a small predeclared paired-seed accuracy cohort. No evidence
that this yields a lower final L2 yet; no full training/default/physics change.
Relation: twophase-repeatability.


## 2026-10-27 — Audit SOAP against primary implementations before blaming algorithm

Decision: user asks whether the installed SOAP implementation is incorrect.
Verify actual pinned dependency provenance and compare author PyTorch, JAX
pinned/current and independent implementation under matched arguments/gradient
streams, including initialization/step counting/QR refresh/moment coordinates.
Distinguish formula defects, intentional choices and finite-precision rank
deficiency. The prior sensitivity probe alone is insufficient evidence of
a SOAP implementation bug. No package/default replacement or long training.
Relation: soap-implementation-audit.


## 2026-10-27 — SOAP core parity passes; distinguish precision and inactive decay differences

Decision: actual author PyTorch, installed pinned SOAP_JAX0.2.2 and independent
pytorch_optimizer source classes complete16matched gradient-stream cases each
(1D/2D/3D, partial axes, bias toggle, three refresh boundaries). With shared
orthogonal basis tape in FP64, max parameter gap2.22e-16, physical first-moment
gap5.88e-15. This directly checks count/projection/refresh/moment transport; no
core translation defect is found in tested paths. Native differences align
with author FP32 eig/QR and independent FP32 QR versus JAX parameter precision.
Author's nativeFP32 one-ULP initial-gradient perturbations yield62–78% second-
update differences; independent nativeFP64 measured perturbations yield74–84%.
Thus rank-deficient initialization sensitivity is not unique to JAX. The
second gradient is synthetic/common in these single-block sensitivity controls,
not a new PINN L2 result. Real nonzero-weight-decay ordering difference exists:
author decays the updated parameter; JAX decays the old parameter. Current
factory uses default0decay, so it cannot explain current training variation.
Record differences rather than silently substitute libraries or claim a fix.
Relation: soap-implementation-audit.


## 2026-10-27 — Current SOAP already includes upstream stale-EMA fix; factory passes recurrence

Decision: pinned upstream README explicitly documents an older non-refresh-step
EMA staleness fix. Current source and48stream runs verify this is not present
in installed0.2.2; installed file also exactly matches prior diagnosis's
archived upstream source. Do not conflate known historical upstream defects
with current behavior. A separate1005-step NumPy-coordinate recurrence checks
the actual project factory's global clipping, continuous LR decay, first-step
skip, effective bias count and epsilon placement; max parameter gap1.79e-9
is within the declared FP32 LR-schedule rounding allowance2e-8. Author source
also reproduces FP64 matrix/default-FP32 Gram dtype error; reference runs
explicitly align Torch default dtype with parameter dtype, retaining author's
FP32 eig/QR casts. No installed dependency or runtime default is modified.
Relation: soap-implementation-audit.


## 2026-10-27 — Defer SOAP stability work outside the research mainline

Decision: user explicitly asks to record this issue in a standalone Markdown
file and revisit only when time permits. Create docs/issues/soap-repeatability.md
as low-priority/deferred, with symptoms, measured evidence, implementation-audit
limits, direct artifact/script links and a future resume checklist. Existing
diagnoses remain archived evidence; prior proposed follow-up protocols are not
active instructions. Do not continue initialization changes, dependency swaps
or larger training cohorts unless the user explicitly resumes this issue.
Preserve current strategy/reference/checkpoints and stop the side investigation.
Relation: soap-issue-record; supersedes priority of earlier SOAP follow-up plans.

## 2026-10-27 — Recommend elastic precipitates as the next new coupling

Decision: after the user closes the current two-phase pilot and requests further
phase-field/nonlocal examples, recommend elastic precipitate shape relaxation
(PFHub4) to join existing phase and elasticity capabilities. Thermal dendrites
(PFHub3), AT2 fracture and periodic spinodal decomposition are alternatives
with respectively anisotropic-operator, irreversibility and lower-implementation
cost tradeoffs. This is a recommendation, not authorization to implement a new
physical model. PFHub4 uses fictitious CH relaxation; its phase-dependent,
anisotropic misfit elasticity is not a drop-in constant ElasticD call. Preserve
the distinction between nonlocal differentiation and native integral physics;
no automatic advantage or novelty claim. Current prescribed-flow pilot remains
distinct from coupled CHNS, and SOAP investigation remains explicitly deferred.
Relation: phasefield-next-cases; extends phasefield-case-recommendations.

## 2026-10-27 — Publish the completed transport and optimizer-audit snapshot

Decision: user explicitly authorizes commit and push of current contents before
elastic-precipitate development. Save all current tracked/untracked project work
(including existing research archives) on dev, regular-merge dev into main and
push origin main only, then return to dev. Snapshot validation: 22 focused
two-phase unittest checks pass, artifact inventory passes 6 cases/345 directories,
and git diff --check passes. pytest is unavailable; use the existing unittest
suite without changing dependencies. No new numerical case implementation is
included in this pre-development snapshot. Relation: elastic-precipitate-pilot.

Snapshot packaging note: staging exposes upstream whitespace in the verbatim
SOAP source/license evidence. Preserve those exact source bytes and declare a
narrow .gitattributes whitespace exemption for that archive's sources directory;
project code and all other documentation keep normal whitespace validation.

## 2026-10-27 — Start a reduced periodic coherent-precipitate pilot

Decision: use a homogeneous-modulus, periodic 2D small-strain elastic/CH pilot,
with fixed zero macroscopic strain and zero-mean periodic displacement. Define
h=(1+phi)/2 and eigenstrain E*h; quartic chemical energy, isotropic phase-gradient
energy and elastic energy 1/2(eps(u)-E*h):C:(eps(u)-E*h). Differentiate this
single energy for chemical potential and equilibrium. Isotropic equal moduli
allow exact differentiable Fourier elimination of mechanical equilibrium;
PINN learns phase/mixed chemical potential rather than a separate displacement
network. A uniaxial E generates directional shape preference. Nonlocal pair
Laplacian enters phase gradient energy and CH diffusion, while mechanics remains
spectral: explicitly a hybrid, two-way coupled reduced formulation. Independent
NumPy/SciPy reference uses separately assembled Fourier Green coefficients and
space/time refinement. Reject an immediate full PFHub4 implementation because
variable anisotropic moduli/free boundaries would obscure first-route validation;
this changes model/BC/potential relative to PFHub4 and will be labeled as a
simplified pilot, not its reproduction. SOAP issue remains deferred.
Relation: elastic-precipitate-pilot; sources PFHub4 and Hu/Chen2001.

Pilot parameter preflight: the first independent reference used E_xx=0.35,
lambda=2,mu=1 as an algebraic energy-scale check. Preserve it at the separate
results_periodic_pilot path. Before training choose E_xx=0.01 and scale both
moduli by1225, retaining identical C*E^2 and phase trajectories while using1%
misfit. Regenerated results_periodic_smallstrain_pilot is the canonical
reference; it passes all-field time/grid controls. The old large-eigenstrain
reference is a preflight, not a trained result or material calibration.

## 2026-10-27 — Close the first elastic-precipitate route pilot with explicit limits

Decision: retain the validated periodic homogeneous-modulus default as a pilot,
not as an exact PFHub4 or full mechanical-network result. SOAP5000+LBFGS500
native pooled phi0.0387%, solved-u0.0185%, stress-component0.0354%, q3.807%;
common refined local phase0.5420%. q at t0 remains16.42% inaccurate despite
exact phase IC, so no all-field subpercent claim. Independent time/grid,
energy derivative, acoustic equilibrium and CPU saved-checkpoint checks pass;
reference/predicted terminal shape ratios0.95860/0.95876 versus uncoupled1.0.
L-BFGS stops at its iteration budget. One seed and modest deformation do not
establish robustness or a nonlocal advantage. Do not expand scope into harder
coupling or SOAP fixes automatically. New development remains uncommitted on
dev after the explicitly requested pre-development main publication. The initial
full-run CLI return status was corrected and separately validated by an exit0
entry smoke without rerunning unchanged numerical training.
Relation: elastic-precipitate-pilot.

## 2026-10-27 — Compare local spectral and local AD precipitate diffusion explicitly

Decision: user asks for local results. Existing local_spectral is a local-PDE
Fourier discretization, not a point-network AD baseline. Run it unchanged as
one control and add an explicitly named local_ad mixed-Hessian control so the
result distinguishes these algorithms. Keep prescribed phase IC/mass/network,
exact spectral mechanical elimination, FP64/ordinary, initializer/time samples
and SOAP5000+LBFGS500 fixed; only phase spatial differentiation and run name
change. Both local paths use the already-refined local reference. The projected
phase has a uniform spatial-query shift, so its point-network Hessian is valid;
time derivative still differentiates the full-grid projection. No reference,
default, SOAP issue or Git history changes. Relation: precipitate-local-comparison.

## 2026-10-27 — Report precipitate local controls on a common reference

Decision: complete local spectral and AD controls with identical initializer,
config except method/name and SOAP5000+LBFGS500. Common-local pooled phi
spectral0.0599%/AD0.0677%/nonlocal0.5420%; native nonlocal0.0387% remains valid
against its different target. Reference native/local gap0.5378% explains the
principal common-target error floor; do not compare unlike targets as though
all were continuum errors. Trainer times183/680/183s show AD cost, not a
nonlocal speed advantage over FFT. Source/initial byte parity, manufactured
mixed residual/parameter gradient, CPU checkpoint and independent saved-field
checks pass. Initial q~30% and one-seed/historical timing scope remain explicit.
Retain existing default and defer horizon/optimizer/stability investigations;
user requested results, not a promotion or broader optimization campaign.
Relation: precipitate-local-comparison.

## 2026-10-27 — Explain cubic coordinates separately from conservative constraints

Decision: ground the requested explanation in current source. z=phi+phi^3 is
Fc' for Fc=phi^4/4+phi^2/2, giving a monotone unbounded coordinate and finite
sensitivity at pure phases; this is a chosen convexification, not a guarantee
of easier neural optimization or a new inverse-J residual loss. State the
conditional weakly-convex-potential extension and actual overshooting reference
range. Explain spectral conservative flux, reciprocal pair diffusion and exact
grid-mean projection as three distinct mechanisms. Finite PINN residuals can
still cause mass drift without projection; enforced mass is not learned
conservation, zero-contour area or energy conservation. Projection globally
couples the scalar map, so its full Jacobian is P*diag(g'), not g' alone.
Historical map ablation improvement is modest and same-seed variability prevents
claiming stable general benefit. No new training or production strategy change.
Relation: twophase-map-conservation-explanation.

## 2026-10-27 — Remove the redundant soft mass term under hard conservation

Decision: user points out that exact mass projection makes an additional mass
loss unnecessary. Current two-phase factory still evaluates a third mean-square
penalty, although projection reduces it to roundoff. With explicit phase_mass,
construct only the two PDE losses/weights; do not read mass_weight or compute
its penalty. Remove the unused weight from the canonical hard preset and make
validation require it only for the unprojected legacy three-term path. Preserve
old serialized hard configs with the now-ignored extra weight and unchanged
network leaves/artifacts. Precipitate already uses two PDE terms. Prefer actual
removal over retaining a computed third term with weight0; no full retraining
or claims of improved L2/reproducibility. Relation: twophase-remove-redundant-mass-loss.

## 2026-10-27 — Test cubic-map removal with a fresh matched pair

Decision: user asks whether removing the cubic coordinate greatly worsens
accuracy. Run the existing train_vortex_consistent additive preset and current
train_vortex_conserved cubic preset serially with seed42 and the same nonlocal
operator, exact IC/mass, conservative flux, FP64/ordinary and SOAP5000+LBFGS1000.
Both use the newly cleaned two-term PDE loss; do not mix that change into a
comparison against only an old run. Same underlying initial network parameters
and IC do not imply identical provisional future fields under different maps;
that is part of the parameterization change. Keep all results and final-budget
metrics, no tuning or default promotion, no SOAP reproducibility investigation.
One pair can quantify this run, not establish statistical superiority.
Relation: twophase-map-ablation.

## 2026-10-27 — Treat the cubic coordinate as optional after the fresh ablation

Decision: report both full-budget seed42 cold starts and independent CPU replays.
Direct/cubic common-local pooled phi3.2006%/3.2522% is effectively comparable;
terminal3.6215%/2.9159% and terminal band14.8632%/11.6362% favor cubic, while
pooled band13.7798%/14.2428% favors direct. Trainer212.38/217.83s. Removing
the map does not cause a large pooled-error regression in this pair, but late
accuracy changes measurably. Do not describe the map as necessary, uniformly
better, or a proven optimization preconditioner. One matched seed with known
trajectory variation is not a stability conclusion. Keep both explicit presets
and existing recommendation unchanged; reject favorable old-checkpoint-only
comparisons, further tuning or an unsolicited SOAP investigation. Pooled q
errors60.0%/58.1% remain explicit. Both exact-mass runs use only two PDE losses.
Relation: twophase-map-ablation.

## 2026-10-27 — Default two-phase output to additive with explicit cubic opt-in

Decision: user prioritizes cross-example generality and requests default-off.
Declare phase.map=additive in train_base, let the recommended conserved vortex
inherit it, and allow the existing --config.phase.map=inverse_cubic override.
Extend validation to accept explicit additive; retain missing-phase legacy
configs unchanged. Prefer one existing string switch over another boolean,
new mapping implementation or duplicate preset. Hard IC/mass, conservative flux,
original residual and optimizer budgets are independent and unchanged. Freeze
historical causal/initial-time/long-refinement cubic controls explicitly so the
default switch does not silently alter their experiment definitions. Preserve
recorded run config/model paths and identify old cubic results as historical;
use the fresh additive run as current default evidence. No retraining, SOAP
work, changes to other examples, or Git history operation.
Relation: twophase-optional-map; twophase-map-ablation.

Validation detail: the prior hard-mass gradient test perturbed the phase output
bias. With additive output this is a spatial constant removed exactly by the
mass projection, leaving a zero derivative whose relative finite-difference
check is dominated by cancellation (4.44e-10 finite difference versus2.78e-17
AD). Probe an output weight with spatial variation instead; keep the existing
3e-6 relative tolerance and physics unchanged. Normalize tuples/lists through
JSON when comparing a live config with a saved config. These are verification
corrections, not a numerical fallback or altered constraint.

## 2026-10-27 — Clarify that the current two-phase pilot has no solved NS system

Decision: answer the user's NS/first-derivative question from current source.
The pilot solves only mixed advective CH for phi/q with a prescribed analytic
divergence-free velocity. Recommended spectral_flux computes the divergence of
nodal velocity-phase flux by FFT; legacy advection uses point-network AD.
Time differentiation is a JVP of the full physical projected fields; only the
negative Laplacians use the finite-horizon nonlocal operator in nonlocal mode.
Local-AD controls retain the selected advection scheme. Correct the stale
general statement that all first derivatives use AD; do not add NS, redesign
operators or relabel phase error as full CHNS accuracy. Fourier differentiation
is a global evaluation of a local derivative, distinct from finite-horizon
nonlocal interaction physics. No numerical/default/training/Git change.
Relation: twophase-ns-derivative-scope.

## 2026-10-27 — Assess all-nonlocal spatial differentiation with paired operators

Decision: all spatial derivatives are feasible through finite-horizon gradient,
divergence and Laplacian operators; retain time JVP and parameter AD. Current
prescribed-flow CH only needs a new flux divergence, while future NS needs
pressure/velocity/viscous/capillary compatibility. Consult Du/Tian arXiv1805.08261
Sections2–3 (periodic nonlocal Stokes and conditional kernel stability), plus
Du et al.2013 vector calculus. Do not infer that all kernels or arbitrary
discrete substitutions give a stable coupled CHNS solver.
An independent NumPy nodal-periodic candidate uses moment-corrected G and
D=-G^T. Constants, summed divergence, adjointness and phase-advection/capillary
work cancellation pass at~1e-14, but an alternating checkerboard has G nearly0
while the pair Laplacian acts strongly. Thus adjointness alone does not ensure
pressure stability, and -DG is not the existing pair Laplacian. Reject blind
Laplacian factorization or an accuracy/speed promise. This is a feasibility
discussion with a diagnostic, not implemented first derivatives or NS, a
default switch or training request. Production/reference/artifacts unchanged.
Relation: fully-nonlocal-flow-assessment.

## 2026-10-27 — Test nonlocal first derivatives on prescribed-flow CH first

Decision: user requests an actual effect test. Add optional nonlocal_flux with
periodic moment-corrected nodal gradient G and negative-adjoint divergence D,
using the same cubic radial horizon as the pair Laplacian. Retain that positive
pair Laplacian rather than substituting -DG: known gradient null modes remain
explicit, and no pressure/NS stability claim is made. Start with direct output,
same hard IC/mass and original two PDE losses, FP64/ordinary, SOAP5000+LBFGS1000.
Run fresh spectral/nonlocal-flux controls with seed42 and same initial network.
Create a separate native reference with independent Fourier symbols and dt
refinement; use the SAME already-refined local PDE reference for cross-method
errors. New-mode identity explicitly includes advection, while old identities
remain unchanged. Old data/checkpoint paths and defaults stay intact. No
unrequested horizon/kernel tuning, stabilization, full NS or SOAP work.
Relation: twophase-nonlocal-flux; fully-nonlocal-flow-assessment.

Pre-training validation: ten focused numerical/legacy transport checks pass.
New native dt2e-4/1e-4 reference differences are1.3384e-5 max phase and1.4734e-4
max chemical; unchanged common-local fields are reused explicitly from their
validated direct path, rather than regenerated with a different target. Native
phase differs9.219% pooled/3.858% terminal from common local, versus the old
pair-only diffusion reference gap~1.28%/1.17%. Keep this measured model/
discretization bias separate from PINN optimization; it is not a strict error
floor. Both new cold-start raw initial checkpoints and37source snapshots
match. After their snapshots were captured, add validation-only rejection of
the unsupported nonlocal-flux/local-diffusion combination; no executed run
branch or numerical formulation changes. Its focused schema/common-target
check passes. Retain the same horizon/kernel; no post-result tuning.

## 2026-10-27 — Retain spectral flux after the complete first-derivative control

Decision: both fresh seed42 runs finish SOAP5000+LBFGS1000 and pass independent
CPU field replays. Common-local pooled/terminal phi FFT2.9236%/3.1270% versus
all-spatial-nonlocal8.5448%/4.5147%; native pooled3.2435%/2.7625% uses DIFFERENT
targets and must not be labeled a shared accuracy gain. Trainer213.41/217.63s
shows no speed benefit. Native nonlocal first derivatives already change the
reference by9.219% pooled and cause large overshoots[-1.546,1.586], reproduced
in kind by the trained phase[-1.415,1.378]. q common-local errors55.3%/147.6%
remain explicit. This is evidence of substantial transport discretization/model
bias at64x64/delta0.04 with this centered cubic-moment operator; it does not
prove all-nonlocal methods are worse or uniquely attribute the result to a
checkerboard mode. Keep optional research preset and the original FFT default.
Reject hidden stabilization, more training or horizon/kernel tuning within this
matched control. No NS/pressure or robustness claim, no SOAP/Git work.
Relation: twophase-nonlocal-flux.

## 2026-10-27 — Defer nonperiodic boundary work and retain FFT first derivatives

Decision: user explicitly asks to record the FFT periodic-boundary limitation,
defer deeper work and keep the current FFT first derivative. Record a standalone
issue linked from README/PROGRESS. The recommended conserved vortex keeps
spectral_flux, independent nonlocal pair Laplacians, time JVP and direct phase
output. Current Fourier differentiation and nonlocal neighborhoods both assume
periodic geometry; network BC constraints alone do not generalize those
operators. Do not launch a boundary redesign, resume nonlocal first-derivative
optimization or add NS without an explicit new request. Existing configs,
references and artifacts stay intact. This is a documentation-only deferral,
not a default/physics change or a blocked numerical task.
Relation: twophase-fft-boundary-issue; twophase-nonlocal-flux.

## 2026-10-27 — Extend coherent precipitation through unequal particle interactions

Decision: user asks for a less trivial precipitate case. Retain the declared
quartic CH energy, homogeneous isotropic elastic equilibration, periodic
zero-macrostrain boundary and1% anisotropic eigenstrain. Add an explicit
multiple-particle IC as a smooth union of periodic tanh particles; only the
initial field is constrained. Preflight unequal particle sizes/non-symmetric
positions over a longer horizon and stronger elastic/interface competition
before choosing the final case. This supplies morphology/coarsening/elastic
interaction without inventing a heterogeneous constitutive law or claiming
PFHub4 reproduction. Keep old schema/arithmetic/checkpoint leaves and the
simple default, use separate config/reference/log paths. Refined references
and zero-eigenstrain control must show actual complexity before PINN accuracy
claims. Exact mechanical elimination remains explicit, not a learned-u claim.
Sources: existing energy derivation and PFHub4 overview (multiple-precipitate
shape/coarsening motivation); its detailed BC/potential/material choices are
different and are not silently adopted. No Git operation or deferred work.
Relation: precipitate-multiparticle.

Reference-only preflight selects three initial centers(.35,.32),(.67,.36),
(.40,.68), levels0.18/0.11/0.065, shared width0.035/background-0.95, T4 and
fourfold elastic moduli(lambda9800,mu4900), keeping eigenstrain1%. At native63
the smallest component disappears and the largest elongates; uncoupled control
instead merges the lower pair. No future shape is prescribed. Freeze this
physical case before training. A t0 spatial precheck finds q difference0.2948%
between127/255, above the existing0.2% criterion; increase the coarse local
reference validation grid to191, keep fine255 and unchanged tolerance/IC.
Retain paired nonlocal and local_spectral training controls with the same
current strategy/budget; no local AD run is needed to establish this extension.

User steering supersedes that comparison choice: use local AD as the PRIMARY
control, with the same multi-particle model and SOAP5000+LBFGS500 budget.
The local spectral run completed just before the instruction; retain its
artifacts as exploratory history, exclude it from the main comparison and do
not rerun it. Launch local AD through train_multiple.py with explicit
--config.nl.method=local_ad, keeping the existing source snapshots unchanged.
New analysis must measure mass relative to the directly sampled hard-IC mean;
the common fine-grid local field transfer differs2.88078e-6 in mean and0.2091%
initial phase L2. This is reported discretization mismatch, not conservation
failure and not grounds to relax tolerances or rewrite the reference.

## 2026-10-27 — Keep harder precipitate results as an opt-in baseline

Decision: complete the user-requested nonlocal/local AD comparison with the
frozen three-particle,T4,fourfold-modulus case. Same initialized bytes,21 source
files and SOAP5000+LBFGS500 produce common-local final pooled phi8.0304%/
12.8981%, terminal9.1820%/19.2435%, trainer183.34/674.27s. Both independent CPU
replays and physical audits pass. Native nonlocal pooled phi7.3559%, so the
1.2353% native/local target gap alone cannot explain remaining training error.
Do not promote this untuned harder case as the default or claim stable operator
accuracy ordering from one seed. Retain original simple pilot and expose the
new config through train.py. Best validation checkpoints occur before LBFGS
completion; record best and final-budget results separately, using the latter
for primary matched fields. Reject extra optimization, seed tuning or SOAP
investigation in this case-extension task. Late small-particle disappearance
and high initial q remain limitations. Solved mechanics remains spectral for
both phase differentiation schemes. Completed local spectral exploration is
preserved but excluded from the requested primary comparison. No Git operation.
Relation: precipitate-multiparticle.

## 2026-10-27 — Recommend confined CH for the Neumann geometry study

Decision: assess, rather than implement, a new phase-field case. Recommend
constant-mobility quartic CH phase separation/coarsening in a smooth elliptical
container with two unequal impermeable circular holes, neutral surface energy
and no mass flux on every wall. Compare nonlocal pair diffusion with local AD,
using independent mixed-FEM local reference plus a separately audited native
nonlocal solve. Avoid mechanics/NS/anisotropic wetting coupling in the first
boundary-focused example; retain existing examples and deferred FFT issue.
Natural graph/regional closure eliminates external exchange and a separate
boundary-normal loss for the declared nonlocal problem; it is NOT exact
pointwise classical Neumann enforcement at finite horizon. Symmetric pair
weights, physical quadrature volumes, geometric visibility and local-limit
boundary convergence require validation before an advantage claim. FEM already
incorporates homogeneous Neumann weakly, so do not claim uniqueness to nonlocal.
Published complex-domain CH examples and nonlocal Neumann/local-limit theory
support feasibility, not guaranteed PINN accuracy or arbitrary-kernel convergence.
Relation: phasefield-neumann-candidates.

## 2026-10-27 — Begin confined CH pilot after preserving prior results

Decision: user authorizes trying the proposed ellipse+twohole case and first
committing current work. Commit728e5b9 on dev preserves prior results; no
merge/push. New independent example confined_ch2d uses physical triangle-centroid
areas, kernel120/(pi delta^4)*(1-r/delta)^2 and symmetric line visibility to
exclude paths crossing impermeable holes. Integral second moment is2I in2D
(radial integral delta^4/60), fixing interior negative-Laplacian normalization;
no boundary row normalization is introduced. Local-limit boundary consistency
is measured, not assumed. Independent P2 mixed FEM uses standard theta=.5 CH
weak forms per DOLFIN demo; native SciPy BDF graph reference uses its own
assembly. Smooth deterministic IC vanishes to order4 at every analytic wall,
so phi and chemical-potential normal derivatives are compatible initially.
Both PINNs share hard initial phi and physical weighted mass, direct output,
original mixed residuals, FP64 ordinary/SOAP; local AD alone has both boundary
normal losses. Geometry/physical scales remain preflight choices until frozen.
Reject bounding-box area/N quadrature, cross-hole bonds, periodic FFT reuse,
new mechanics/NS coupling and predeclared accuracy superiority.
Relation: confined-ch-neumann; phasefield-neumann-candidates.

Preflight confirms the first confined morphology at T1 with epsilon.05,M.02,
beta1,IC amplitude.3/flattening width.04. Freeze these physical choices before
training. Initial phi and local mu normal compatibility follows fourth-order
wall vanishing, not any future shape constraint. Gmsh is isolated into its
own subprocess because its shared MPI/PETSc stack conflicts with DOLFIN when
loaded together; do not mix environments or suppress actual solver errors.

Reference gate fails for CN/P2: phase max space/time0.581%/1.214%, mu56.4%/
69.8%; native BDF refinement passes1.64e-7 max mu. Do not train or loosen
thresholds. Stiff startup and mass-inverted interpolant derivatives are plausible
sources, not proven unique causes. Replace CN by BE-started BDF2 on the same
mixed weak form, and compute continuum t0 mu from an independently derived
analytic product-rule Laplacian (checked against JAX). Initial phase/model/
geometry/horizon and acceptance thresholds remain fixed. Save failed reference
as reference_cn_failed.npz/json and all subsequent FEM stage fields for diagnosis.

BDF2 reference passes fixed gates: max phi space/time.00581/.0003769,mu.002051/
.001449; native mu time1.64e-7, mass drift<=5.38e-16, saved energies decrease.
Native/local phi gap4.20767% and mu32.3404% are measured pretraining baseline
bias, not a guaranteed error floor or a PINN benefit. Proceed with the frozen
physical case and declared horizon without fitting it to the FEM target.

## 2026-10-27 — Retain confined pilot with a precise Neumann claim

Decision: both seed42 cold starts complete SOAP5000+LBFGS500 and CPU replay.
Common-local final pooled phi NL4.1935%/AD5.6639%, terminal4.9998%/3.8354%;
trainer146.47/529.03s. Native NL pooled/terminal.8898%/.6469%, with pretraining
native/local gap4.2077%. Keep the first pilot; do not claim a stable precision
ordering or attribute faster convergence solely to Neumann treatment. Same
initial bytes/18sources/config except method/name; original defaults untouched.

Important limitation: local AD wall-normal phi RMS at t1 is.0158-.0255; native
NL MLP RMS1.66-8.79 is appreciably nonzero. This validates a closed physical-
volume pair graph with no extra normal losses, not automatic pointwise local
Neumann. Native horizon effects vs unconstrained MLP boundary extension are
not isolated; weak FEM already handles natural Neumann as well. Further joint
horizon/mesh/boundary validation precedes stronger claims. Shared hard mass
also prevents attributing neural conservation solely to graph closure.

Initial mu common error83.0%/91.1% and initial chemical residual79.3%/84.6% of
fixed final loss are the major current fitting weakness. Positive-time mu errors
6.71%/10.11% remain. No unrequested new tuning, seed selection or SOAP work.
All5 numerical checks, independent refined references, exact initialized/source
pair audit, CPU final replay and physical diagnostics pass. No new-result Git
commit: only the explicitly requested prior snapshot728e5b9 was committed.
Relation: confined-ch-neumann.

## 2026-10-27 — Enrich confined CH morphology before more optimization

Decision: user finds the weak initial phase and late diffuse interfaces too
simple. Add a separate explicit multimode coarsening preset, retain base pilot
and artifacts. First use deterministic six-wave tanh-saturated physical initial
phase, existing fourth-order wall compatibility, smaller epsilon and longer
horizon; keep geometry/model/flux unchanged. Validate reference morphology,
phase purity, topology and resolution before training. Initial tanh is an IC
shape definition, not a learned-output map or future-motion prior. Analytic
chain/product-rule Laplacian must agree with independent AD, and static IC
metadata must preserve old checkpoint trainable leaves. No Git operation,
SOAP work or pointwise automatic-Neumann claim is authorized by this critique.
Relation: confined-ch-coarsening; confined-ch-neumann.

The six-wave T3 preflight sharpens phases (64.6% pure) but retains about5 large
bands, so do not promote it as sufficiently complex. Analytic initial-only
screen yields12 significant components for both10/12 balanced waves; choose10
with fewer explicit terms. User then limits the horizon to1.5s: honor T1.5,
use dt.005/.0025 and21 snapshots, no T3 training. Preserve the6-wave candidate
path/config and write the selected10-wave case under coarsening_multimode10.

Selected10-wave T1.5 preflight shows27.1% ->46.3% pure-phase area, nontrivial
early restructuring and10 ->8 significant coarse-FEM sign regions. Exact
analytic initial data has12 such regions on the same query grid; the count is
threshold/resolution sensitive. Freeze the physical IC/epsilon/horizon now,
before inspecting PINN errors. Keep original preset as the baseline and new
case opt-in. Coarse initial interpolation error1.131% motivates independent
mesh/time validation; never infer reference accuracy from an appealing plot.
All selected multimode derivative/compatibility/gradient tests pass and old
checkpoint fields agree within2.45e-15. Reference refinement is in progress;
no new trained accuracy or automatic classical-Neumann claim is made.

The first .02/.014 reference phase mesh gate necessarily fails at t0: their
same-IC P2 interpolants differ1.1257%, above1%. Refine to .014/.01 without
changing physical choices or tolerances. Existing .014 stages are reused only
by explicit archived reconstruction with physical identity/mesh/request checks;
new .01 stages use the same independent FEM routine and both original dt values.
Separate single-process FEM stages may run concurrently on CPUs; no JAX GPU or
MPI run is active. Preserve the failed first reference before replacing it.

Finer .014/.01 reference passes the original gates: max phase mesh/time.55193%/
.04796%, mu3.01351%/.17959%; local/native mass drift<=1.05e-15 and saved energies
decrease. Freeze and retain the richer case as an opt-in physical benchmark:
terminal pure fraction46.14% and12 ->9 significant sign regions, with threshold/
mesh caveats. Stop this case-extension task after validated reference delivery;
no new PINN pair or accuracy improvement is claimed. Full-grid IC quadrature
change5.66% atdelta.03 and native/local phase gap3.779% remain separate
finite-horizon/discretization diagnostics. Original default/results retained;
final reference, failed first pass, sources and plots are explicitly indexed.
All workers idle, no Git operation. Relation: confined-ch-coarsening.

## 2026-10-27 — Train the validated richer confined CH case

Decision: user asks to continue PINN training. Run the frozen train_coarsening
preset through canonical train.py: paired seed42 nonlocal/local AD cold starts,
FP64 ordinary, SOAP5000+L-BFGS500, same initialization/temporal rule/budget and
refined FEM common target. Keep native errors separate, report best/final and
actual runtime with phase/mu/physical audits. Reject spectral comparison, new
physical tuning, transformed loss or output map, seed shopping and SOAP side
work in this task. Original pilot/default/artifacts remain; new unique run
paths. No Git authorization or FEM/GPU concurrency. Relation:
confined-ch-coarsening-training; confined-ch-coarsening.

Both frozen cold starts finish5500 updates but fail phase learning: common
pooled NL82.96%/AD82.95%, terminal94.55%/99.41%, trainer174.65/696.63s; both
best-validation checkpoints are untrained step0. Retain and index this failure,
do not promote defaults or tune the physical case after seeing errors. Own-
native NL83.02% vs native/local target gap3.779% excludes bias alone as a
sufficient explanation. Strict final/best CPU replays,19sources/initial/config
parity pass. Corrected audit-only missing x64 initialization without changing
models or loosening tolerances; failed audit log retained.

Initial chemical loss contributes52.66%/39.46% of the fixed17-time objective,
but positive mu errors119.1%/123.3% and wrong purity/energy evolution show a
broader fit failure, not an isolated t0 defect. Fields change substantially
from IC; do not call them uniformly collapsed/frozen. Capacity, hard lifting,
sampling and optimization need separate future controls, not unsupported
causal claims. End this requested training/diagnosis experiment with accurate
failed results and unresolved accuracy explicit. No extra tuning, SOAP work,
physics/reference change or Git action. Relation: confined-ch-coarsening-training.

## 2026-10-27 — Diagnose and optimize failed richer CH training

Decision: user explicitly requests diagnosis and improvement. Freeze the physical
case/reference and retain failed controls; directly measure PDE gradient balance
and representation fit before attributing failure to one cause. Test general
IC lifting, declared row metrics and temporal strategies with separate ablations,
then full-budget cold-start/field/replay validation. Supervised reference fitting,
if used, is a representation diagnostic only and must never be reported as a
PINN improvement. Exponential IC blending, if tried, fixes only t0 and leaves
arbitrary positive-time fields; no future shape/trajectory is imposed. Reject
changing IC/epsilon/T to ease fitting, seed shopping, reference training labels
or reviving SOAP implementation work. No Git operation authorized. Relation:
confined-ch-optimization; confined-ch-coarsening-training.

Direct probe finds initial phase RMS/PDE-speed timescale.006755 vs first
uniform stratum width.1875. At the failed final model PDE gradient cosine is
-.826 (positive-only-.737); gradient norms are comparable, not an unmeasured
orders-of-magnitude phase dominance. Additive lift requires raw-phase RMS6.22
at first snapshot.075 vs.797 for exponential tau.15. However blend-only pilot
2000+100 worsens common pooled phase91.53%: reducing lift amplification alone
does not solve causal learning. Proceed to explicit early-time sampling and
expanding-horizon curriculum, record its nonuniform residual measure. No physical
timescale or future solution is imposed by these optimizer coordinates.

Supervised diagnostic demonstrates same64x4 architecture can fit phi4.24%
(additive) or2.62%(blend), not a PINN result/capacity impossibility proof.
PDE log-time/horizon pilot improves common phase to52.98% vs82.96%; log-time
coordinate and frozen biharmonic metric alone remain around50%. Add an exact
native chemical elimination control: mu=beta(phi^3-phi)+epsilon^2 A phi,
train only phi_t+M A mu. This is exactly the same graph CH ODE used by the
independent native solver, not a future-reference prior. Delete chemical loss
and unused mu head. Keep a frozen resolvent P=I+tau*M*epsilon^2 A^dagger A in
physical-volume L2; P is SPD, so P^-1 r=0 iff r=0. Its weighted Cholesky solve
is independently checked; it changes finite residual metric, not PDE roots.
Native eliminated mu is only defined on quadrature nodes; do not fabricate
pointwise boundary-normal diagnostics for it. Local AD elimination is not
implemented; fail explicitly instead of silently changing its model.

Elimination/log-blend/modes8 pilot reaches common phi44.79%/terminal55.51%,
an improvement but inadequate. Test actual sequential time windows: each
window fixes the previous PINN endpoint (never reference data), learns a small
phase increment, derives chemical potential exactly and solves the same ODE.
For local coordinate s in[0,1], phi=phi_start+s*N_theta and residual
phi_s+Delta_t*M*A*mu. This is exactly Delta_t times the physical residual.
Fixed weighted mass and state continuity are hard; derivative/energy accuracy
is checked, not assumed. Use30 log-spaced windows to resolve early stiffness,
5000 total SOAP (650 first,150 each remaining) and500 total L-BFGS
(36 first,16 remaining), warm-start weights but reset optimizer explicitly.
Precompute per-window SPD resolvents; keep dynamic state/factors fixed-shape
JAX inputs to avoid window-by-window compilation. Save an explicit checkpoint
trajectory manifest; no single final-window model is the whole trajectory.
Nonlocal-only initial implementation; no local AD/pointwise boundary-extension
claim. This is a general causal method-of-lines PINN, not supervised rollout.

First full window run completes exactly5000 SOAP+500 L-BFGS: common pooled
phase3.90795%, terminal5.75378%, vs prior82.96%/94.55%. Freeze this configuration
and now independently validate fixed seed2026, with every outcome retained;
no seed selection or hyperparameter change between runs. Replay the complete
state/checkpoint chain and inspect native errors, energy and temporal joins
before promotion. Reference/physical case unchanged. Relation:
confined-ch-optimization.

Independent2026 cold start confirms phase improvement (common pooled3.86634%,
terminal5.67185%). First42 replay/links/mass/energy pass; native phi.724% but
native mu31.0% (terminal102.1%) remains weak. Do not hide derivative-sensitive
chemical error behind phase accuracy. Test one same-budget15-window control
with more updates per window (first800+14x300=5000 SOAP,52+14x32=500 L-BFGS,
maxfun104+14x64=1000), same physics/spatial modes/operator/seed42. This is a
budget-allocation control, not more total training or reference-label fitting.
Keep the validated30-window two-seed result regardless of the control outcome.

### 2026-10-27 — Retain30 windows for richer confined CH; phase success, mu open

Both frozen30-window cold starts pass complete CPU trajectory replay and
source/config parity (31 files; only seed/name differ). Common-FEM phase pooled
3.908%/3.866%, terminal5.754%/5.672%, trainer281.25/288.23s; native phase pooled
0.724%/0.678%. Same5000+500-budget15-window control is slightly worse on phase
(4.008%/5.936%) and native mu (31.35% pooled), so reject fewer windows as the
recommended allocation. No further tuning or reference changes are warranted
for this task. Recommend explicit train_coarsening_windows through train.py;
preserve original simple-case default and every failed global control.

Do not claim all-field convergence: native mu pooled31.01%/29.99%, positive-only
52.98%/51.23%, terminal102.11%/97.87%. Terminal error RMS is comparable to mu
reference RMS, not merely a tiny-denominator artifact. Chemical algebra/mass and
sampled energy pass, but derivative jumps and fixed-grid wall limitations remain.
The bundle includes larger spatial modes,30 stored networks, optimizer resets,
exact elimination and residual metric; equal update counts do not isolate a
single cause or match total parameter capacity. No matched local AD window
advantage claim. Archive full results and plots, separate supervised probes,
register paths and complete diagnosis task. No Git operation. Relation:
confined-ch-optimization.


## 2026-10-27 — User requires one global-time confined CH network

Decision: replace the recommended direction with a single network covering
all[0,1.5]; do not propagate/freeze intermediate states or create slab networks.
Retain historical window artifacts only as comparison. Physics/reference fixed;
chemical elimination and independently derived residual/time conditioning may
be tested without labels. All times enter one objective; any time discretization
or changed residual measure must be explicit and independently validated.
No Git action or SOAP side investigation. Relation: confined-ch-global.

## 2026-10-28 — Test one global space-time residual metric

The resumed baseline full5000+500 run completed after the tool interruption.
Next test an independently checked space-time left residual metric. Given
continuous AD residual r_i at sorted positive times, define e_0=0 and
(I+h_i K)e_i=e_{i-1}+h_i r_i, K=M epsilon^2 A^2. This invertible block lower
triangular map leaves collocation residual zeros unchanged. It approximates a
stable linear evolution inverse; it does not integrate predicted phase or
propagate/freeze network states. All residuals come from one global network,
all parameter gradients flow through the complete metric. Include terminal T
as a residual query and use sum h_i||e_i||_V^2/T. No PDE time derivative is
discretized: phi_t remains AD; backward Euler only defines the loss metric.
Precompute the weighted-self-adjoint A eigenbasis, explicitly check symmetry,
and independently verify weighted dense block solves and gradients first.
This is an optimization hypothesis, not a proven improvement or novelty claim.

Full space-time differential residual metric fails (common phase97.97%, native
97.98%); late fields nearly vanish. Reject as a recommended strategy. Hypothesis:
finite residual quadrature can miss the transient carrying initial-state
information. Test the mathematically integrated CH equation instead:
R(t)=phi(t)-phi0+M A integral_0^t mu(s)ds. Continuous R=0 for all t is equivalent
to the original IVP, and explicitly retains phi0 at every query. Approximate
only the mu integral with one global log-Chebyshev polynomial quadrature matrix,
independently checked for moments and manufactured evolution convergence.
Every temporal value is produced by the same network in one objective; no
field stepping, solver-generated training target, or fixed intermediate state.
Use (I+t M epsilon^2 A^2)^-1 as a declared residual metric. Unlike differential
collocation, finite quadrature introduces a time approximation; check refinement
and continuous differential residual separately before any accuracy claim.

Global integration quadrature validates against an independent native IVP:
32/64/128-node preconditioned defects max1.46e-4/2.65e-6/3.71e-9. Training
still struggles early. Test an IC-preserving increment coordinate
phi=phi0+(1-exp(-t/tau))*N(x,logtime), with known scalar IC as one optional
network input. Zero increment retains IC; no future dynamics is encoded.
Legacy configs retain old features/leaves. Also test Neumann inverse residual
A^-1 r/M=A^-1 phi_t/M+(mu-mean(mu)) on the hard-mean subspace. Lift only the
constant nullspace with its physical-volume projector; independently check
dense solves/gradients. Include t0 evolution residual with exact chemical law.
One global network, all positive-time strata over full interval, no curriculum.

Test a general separable global-time network: one spatial MLP outputs a_k(x),
phi=phi0+s sum_k a_k(x) T_k(2s-1), s=log1p(t/tau)/log1p(T/tau). Each time
basis has global support; optimize all coefficients together, no frozen states.
This amortizes the spatial trunk and supplies temporal resolution without30
networks. Rank24 gives phase degree24 and exact eliminated mu degree72 in s;
80 global quadrature intervals avoid chemical interpolation aliasing. Small
output initialization retains IC as starting guess. This is a trial-space and
conditioning bundle, not an isolated metric gain. One checkpoint covers all t.

Global basis improves phase (~38% at4500) but native mu pooled exceeds700%.
Test a thermodynamic balance term, not phase-only selection: with native
E=sum V[beta/4(phi^2-1)^2+epsilon^2/2 phi Aphi], weighted symmetry gives
dE/dt=<mu,phi_t>_V=-M<mu,A mu>_V for the same CH equation. Add the squared
normalized integral defect (E(t)-E0+M integral<mu,A mu>)/E0, weight1, alongside
the integrated PDE norm. E0 is known IC energy, no future/reference label.
With phase degree24, dissipation degree144; use160 quadrature intervals so
this nonlinear temporal integral is unaliased too. Verify energy variation,
independent dense-matrix objective and gradients. No freezing or time windows.

One further normalization control is warranted by the integral residual's
R(t)=O(t): squaring R with physical dt underweights the initial evolution by
t^2 even though initial state is explicit. Test the time-average residual R/t
(strictly positive queries), with the same spatial resolvent/global basis and
no energy term. This restores finite initial-rate information without initial
trajectory labels, changes only the least-squares metric, and keeps continuous
roots. Record separately from the energy control; do not combine untested
heuristics. After this comparison select/validate a fixed global strategy or
report its accuracy limitation; avoid endless controls.

The R/t global control materially improves phase but still leaves large chemical
errors. Before closing, test one optimizer-only continuation direction: exact
Hessian-vector Newton-CG after the same5000 SOAP updates, using the unchanged
global objective and no new physical constraint. Matrix-free products are AD
of the scalar loss; no external state solve/targets. Limit200 Newton iterations,
record actual value/gradient/Hessian calls rather than equating them to LBFGS
updates. A manufactured time-PDE solve must pass first. This is generic
optimization, not another ansatz/loss or a guarantee of accuracy. No more
formulation variants in this task; validate fixed winner or report limits.


## 2026-10-28 — Reject costly Newton control; check observed terminal oscillations

Newton-CG interrupted at554.979s total inside its CG Hessian product. Only1
iteration logged; no complete Newton result or accuracy claim. Retained SOAP
stage independently replays. A new physical concern emerged in field review:
R/t global model follows morphology early but develops spatial grid-scale
oscillations at terminal time (native mu2716%). For high spatial eigenvalue k,
the integral metric behaves like averaged-in-time perturbation plus a small
instantaneous term ~delta_phi/(t*k); small integrated residual need not bound
instantaneous oscillations. This motivates one targeted recombination, not a
new formulation: same global basis24/N80, use the already independently tested
differential residual and Neumann A^-1 norm, with exactt0 evolution included.
No new shape/architecture/reference prior. All samples/states remain jointly
trained. Compare final phase/mu and energy; do not select based on loss alone.


The instantaneous global-basis control reduces overshoots/chemical defects but
still fails morphology. Test a single literature-backed causal weighting control,
only Eq3.2 of Wang/Sankaran/Perdikaris2022 https://arxiv.org/pdf/2203.07404.
Weights w_i=exp(-strength sum_{j<i}loss_j) use stopped parameter gradients.
One network/all nodes/all coefficients throughout, no time marching or frozen
states. Explicit strength1/minimum1e-8; normalize by sum(weights), a declared
variation from the paper's1/N. SOAP uses adaptive weights; L-BFGS uses uniform
weights so its scalar objective and gradient are consistent (do not recompute
stopped weights inside a line search). Validate this gradient rule independently.
Source is a general training heuristic, not a new physical law or a promise of
window-free accuracy. No reference labels or new architecture. This is the
last causal optimization control on the existing strong model, not a new PDE.


## 2026-10-28 — Isolate capacity after temporal approximation audit

Causal control completes but fails phase56.77%/64.46%; SOAP terminal weight
only.0196, so the fixed5000 budget has not activated full causal coverage.
Do not label it converged. Validation-only free nodal coefficients show rank24
log-time basis can approximate native phase0.05746% pooled/.08887% terminal,
mu.793%/4.322%. This is not a PINN/learned result. Initial derivative defect
still62.99 RMS, so temporal derivative sensitivity is not ruled out; spatial
neural capacity/optimization are also unisolated. Do one capacity control only:
same global basis24, instantaneous Neumann-inverse PDE and81 fixed time queries,
change hidden width64->128. No new loss/constraint/geometry/trajectory prior.
Keep5000+500 budget/ordinary FP64, record parameter/runtime cost. If useful,
freeze and check2026; otherwise retain all failures without SOTA promotion.


## 2026-10-28 — End current global sweep without claiming a solved case

Width128 control completes5000+500,308.02s, phase65.635%/73.925%, native
mu59.396%/188.274%; it does not resolve the one-network problem. Ten completed
single-seed controls now exist plus one interrupted Newton cost control.
Lowest completed phase remains R/t21.54%/43.18%, with native mu258.1%/2716.0%,
energy increase.0671 and overshoots. Do not promote SOTA/default or run seed2026
merely to validate a clearly inaccurate candidate. Preserve every result and
original physical/reference/default paths. Single-network implementation and
sweep are delivered; high-accuracy objective remains incomplete, not blocked
by permissions/data. Next resume must isolate spatial neural fit versus temporal
initial-derivative resolution with diagnostics before further loss variants.
Unconstrained time-basis fitting is not a neural result. Simple terminal-error
correlation with IC is nearzero (phi cosine-.0109; Aphi cosine-.113), insufficient
to support a uniform leftover-IC explanation or invent a new skip constraint.
No Git operation. Relation: confined-ch-global.

## 2026-10-28 — Restore global mixed fields and distinguish scaling from elimination

User asks to inspect phi/mu architecture, field scales and the two PDE losses.
Original learned mode is one shared MLP/two channels; the recent lowest-phase
trial eliminates mu and minimizes one fourth-order evolution residual. Known-IC
native RMS values are phi0=.674445, mu0=.488573, phi_t0=99.6552; validation-only
native terminal mu RMS=.043815. These differ in both amplitude and time scale.
Test globally supported mixed time expansions with explicitly learned mu and
two residuals. Use Neumann A^+r_phi/M, which has chemical-potential units, and
r_mu=mu-beta(phi^3-phi)-epsilon^2 Aphi; dividing both by the same declared mu
scale preserves their relative weighting. Explicit mu output scale=.5 is a
rounded known-IC RMS estimate, independent of future reference labels. Compare
shared versus separate field MLPs at identical ranks/physics/time nodes/budget;
separate means field networks trained jointly on the entire interval, never
sequential time windows. Do not infer a stable ranking from a single seed or
hide mu errors. Existing eliminated checkpoints must keep their templates.
Relation: confined-ch-global; extends the prior diagnostic plan at user request.

## 2026-10-28 — Test an independently checked mixed block inverse

Scaled shared mixed control completes5000+500: common phase58.490%/63.504%,
native mu70.278%/301.481%,265.58s. Separate-field control is running with
identical case sources. Scaling/two outputs alone do not resolve phase accuracy.
One further controlled conditioning experiment will invert the known linear
mixed Volterra block, not alter the PDE or freeze any temporal states. For
R=phi-phi0+M A W mu and C=mu-f(phi)-epsilon^2 Aphi, the block
L=[[I,M A W],[-epsilon^2 A,I]] has inverse applied as
Ephi=(I+M epsilon^2 A^2 W)^-1(R-M A W C),
Emu=C+epsilon^2 A Ephi. W is the existing global log-time integration matrix.
Ephi/Emu have phase/chemical units; use scales1/.5. Check against an independently
assembled dense2x2 block and parameter finite differences. This is ordinary
linear residual preconditioning with globally coupled nodes, not a time-window
solver or future reference prior. Roots preserved at fixed quadrature; finite
polynomial quadrature error is reported separately. Reject promotion if mu or
energy fail even when phase improves. Relation: confined-ch-global.

## 2026-10-28 — Mixed fields improve terminal/chemical metrics but do not solve global training

Three physics-only5000+500 cold starts complete with final/best CPU replays.
Shared/separate/block common phase pooled58.490/71.242/46.106%, terminal
63.504/71.301/38.602%; native mu70.278/74.059/50.509%, block terminal130.065%.
Block has sampled energy max rise0 and improves terminal phase versus prior
R/t43.178%, but pooled phase remains worse than21.540%. Do not promote SOTA/
default or call output scaling alone effective. Separate fields have32,688
parameters versus shared17,904; shared/separate40-source snapshots are identical,
and separate/block initial checkpoint files match directly (no hashes). All
three physical targets/operators/references/budgets unchanged; block also changes
integral residual and norm, so this is not an inverse-only causal ablation.

SAME-network supervised-only field capacity diagnostic (identical initial
parameters,5000SOAP) reaches native phi.43846%/mu2.7160%; no diagnostic weights
enter any PINN. Its independently evaluated block PDE loss8.985e-5 is30.745x
below physics-trained.0027624. Thus this architecture contains a much better
joint field/residual approximation; current block physics optimization path
fails to reach it. This does not prove global optimality or sole optimizer cause.
Its strong loss.45948 remains large, so accurate fields do not guarantee accurate
time derivatives for another norm. Free nodal time projections with known initial
rate/mu reduce strong loss18.57x while retaining sub.1% phase, but are neither
neural nor residual-minimizing fits. No single-source explanation established.

Block boundary band~21.10% area carries57.39% terminal native squared error;
bulk native relative phase28.47% still remains. This is not reference-guided
training reweighting. Next investigate a reference-free initial-linear/temporal
conditioning or continuation path, using the established feasible block objective;
do not widen networks or choose seeds blindly, transfer supervised weights, or
return to frozen time windows. Record proposed formulas/validation before any
next implementation. Accuracy remains OPEN; no Git action. Relation: confined-ch-global.

## 2026-10-28 — User selects eliminated phi, tanh/Jacobian and Fourier controls

User retains phase-only/chemical elimination and explicitly asks to test tanh
with the corresponding residual transform and inspect Fourier frequencies.
No tanh output/residual trial exists in confined_ch2d; previous tanh there was
only the prescribed IC. Frozen references slightly overshoot unit wells (FEM
[-1.02634,1.02517], native[-1.02776,1.02486]); strict tanh cannot represent all
those values. Use declared amplitude1.1 (fixed10% margin about the well scale,
not a fitted future trajectory); retain CLI entry1.0 with its range limitation.

Use u=atanh(phi0/a)+s sum c_k T_k, phi=a*tanh(u+alpha(t)). Solve the scalar
alpha so physical-volume mean is exactly prescribed. A post-tanh additive mean
shift would change the map/range/Jacobian, so reject it. Implicit derivative is
alpha_t=-sum(v J u_t)/sum(v J), J=a*sech²(u+alpha). Eliminated physical residual
r=phi_t+M A[beta(phi³-phi)+eps²Aphi] is transformed to r/J, BEFORE the existing
invertible spatial metric. A does not commute with this multiplication; no
Allen-Cahn-style cancellation of the entire CH spatial term is claimed. For
r/J the mean need not be zero, so use the actual invertible(A+Pi0)^-1, never
silently project away its constant component. Test full chain and parameter
finite differences independently; no numerical Jacobian floor/hidden clipping.

Predeclare4 seed42 cold starts5000SOAP+500LBFGS: fresh eliminated strong modes8
control; tanh/original residual modes8; tanh/Jacobian residual modes8; same
Jacobian scheme modes5. Use instantaneous residuals: tanh composition invalidates
the previous polynomial unaliasing argument for the integral recipe. Physical/
reference/IC/time horizon unchanged, one global model, no frozen states or
supervised weights. Fixed source before the four controls. Fourier features
are sin/cos(pi*k*z) for k1..8, not2pi*k*x; wavelengths x.125/y.1. Initial
fundamental coordinate wave numbers reach5, with higher harmonics from tanh.
Current global basis has NO temporal Fourier embedding (static spatial MLP);
time is log-Chebyshev rank24. Lower to5 experimentally, no assumption that8
is intrinsically excessive; changed input dimension/initialization is recorded.
Relation: confined-ch-global; supersedes the next mixed-block probe at user request.

## 2026-10-28 — Add frequency-only control on the retained best integral recipe

Primary instantaneous controls show map-only phi58.56% versus fresh59.01%;
Jacobian-before-metric modes8 worsens to73.07% (best evaluated71.00%). An
independent step1000 audit finds transformed constant mode only4.25% of its
loss, so reject an unsupported explanation that mean-mode amplification alone
caused failure. Midpoint dense-time loss matches training nodes, no large
between-node defect at that checkpoint. Do not invent another operator ordering
or declare tanh universally ineffective from this single strong-residual recipe.
User also asks whether Fourier frequencies are too high. In addition to the
modes8/5 Jacobian pair, run ONE frequency-only modes5 control on the retained
best phase-only integral R/t recipe, through its existing CLI override. No new
mapping/loss/formulation/default. This tests frequency reduction on the actual
retained strategy; it is not a claim of an identical-parameter/seed-invariant
ablation (input dimension/initialization change). Existing modes8 integral run
remains historical, no fresh matching rerun or stability claim. Keep5000+500,
FP64/ordinary, seed42 and frozen physics/reference. Name
20261028-chtanh-average-m5-01; launch after4primary controls. Relation: confined-ch-global.

## 2026-10-28 — Retain eliminated phi; tanh transform fails these controls, lower band helps R/t

All5 new cold starts5000SOAP+500LBFGS complete. Strong original/tanh-only/
tanh-Jac-m8/tanh-Jac-m5 phase FEM pooled59.012/58.563/73.073/69.271%, terminal
65.162/64.977/78.424/75.100%. Tanh-only phase difference is small versus known
process variability; direct r/J worsens this recipe. Not a universal statement
about tanh/CH, and not a test of tanh with the best integral loss. No hidden
Jacobian clipping, map derivatives/implicit mass or exact chemical law defect
found:2focused tests pass, trained independent derivative max2.3e-12, allCPU
final/best replays pass. Mean mode contributes only.052%/.020% final Jacobian
loss; midpoint objectives agree within1%. Reject claims that either explains
all failure. Constant25ish inverse-J weights can still alter the optimization
path; exact CH diffusion terms cannot globally cancel J.

Frequency-only current-best integral R/t modes5 reaches phi17.9854%/29.3681%,
native mu129.292%/836.597%,190.78s, versus historical modes8phi21.540%/43.178%,
mu258.072%/2716.044%. Phase[-1.34285,1.24822], energy max rise.007078 (old.067052)
remain poor. No secondseed is warranted as a SOTA promotion while these defects
remain. Add explicit train_coarsening_average_lowfreq working preset, identical
to the completed CLI override; keep original simple default and opt-in tanh.
Preserve the old integral/mixed results. User's phase-only preference supersedes
mixed-block as the next primary route. No default/SOTA/Git or reference changes.

Modes8 features have wavelengths.125/.1,9--11 median neighbor spacings: no clear
input sampling violation. Native A² feature gains are2.46--3.30 times modes5;
higher frequency can still stiffen learning. Lower input count/initialization
and one-seed/historical-control limitations prevent a strict frequency-only
causal or stable ordering claim. Keep source-parity records (mapped controls
identical51 files; baseline active functions identical, unused tanh helpers were
stabilized before mapped runs). Next preserve phase-only modes5R/t and address
late chemical/high-frequency errors via a derived single-field full space-time
linear inverse, rather than blindly adding maps/capacity/seeds/time windows.
Relation: confined-ch-global; accuracy remains OPEN.

Clarification for this session's finite-weight observation: inverse-J weights
are state/time dependent, not constant or stopped. Their sampled maximum is
about23.3; the earlier "Constant25ish" wording referred only to finite magnitude.
No weighting floor, clipping or numerical derivative saturation is used.

## 2026-10-28 — User requests an intermediate-difficulty global CH control

Retain the ellipse/two holes, physical parameters (including epsilon .02),
regional delta .03 and collocation mesh .02. Reduce ten initial waves to three
integer waves (1,1), (2,-1), (1,-2), with amplitudes .8/.7/.6 and phases 0/.8/1.6;
keep saturation .98, scale .55 and wall width .03. Shorten T1.5 to .75, eleven
reference snapshots. This changes the physical initial-value problem; regenerate
and independently refine FEM/native references in a new moderate_multimode3
child. Preserve all rich-case artifacts and strict phi/mu refinement gates.
Use the retained phi-only M5 global R/t strategy, rank24, rebuilt80 temporal
nodes, 5000SOAP+500LBFGS, seed42 runtime provenance. No tanh, windows, new loss,
reference supervision or default promotion. This first control tests the bundled
effect of simpler IC/shorter horizon; it cannot isolate either cause alone.
Rejected reverting to the original unsaturated weak-perturbation pilot, because
the user still wants visible phase separation and nontrivial perforated walls.
Relation: confined-ch-global; supersedes the next space-time-metric probe.

## 2026-10-28 — Easier CH improves phase but does not solve global accuracy

New three-wave/T.75 strict independent reference passes (phase mesh/time max
.1627%/.0154%, mu .1857%/.0371%, mass/energy pass). Matched retained M5 R/t
strategy cold-start5000+500 takes188.15s: common-FEM phase5.1557%/9.7665%, native
phase4.2891%/8.9375%, versus rich-case common phase17.9854%/29.3681%. This changes
IC AND horizon, so reject isolated causality/same-IVP method/stable-order claims.
A frozen-IC baseline on new case remains40.84%/47.65%; reference pure area grows
18.75% to42.92% with60.8% field change, preserving nontrivial dynamics.
Native mu45.06%/156.50%, actual error RMS.1981 vs target.1266, phase overshoots
[-1.116,1.174] and151-time energy max rise.0003325 persist. Do not conceal these
or promote SOTA/default. Keep this explicit intermediate benchmark and all richer
results. CPU final/best replays, independent chemical/mass audits pass; no core
formula changes or Git action. Relation: confined-ch-global; difficulty sub-study
complete, global accuracy OPEN. Next controlled option is band5 versus3 on same
new IVP/reference, or separate ten-wave T.75 for IC/time attribution.

## 2026-10-28 — User selects time windows again; document actual switching

User explicitly says to adopt time windows, superseding the earlier no-window
requirement. Select existing validated train_coarsening_windows for the original
rich T1.5 case; preserve original simple default, global/moderate experiments,
physics/reference/old paths. No new training or adaptive algorithm requested.
Boundaries are fixed log1p spacing with tau.005 and30 windows, not loss-triggered.
First650SOAP+max36LBFGS, later150+max16; both archived runs hit L-BFGS iteration
caps in all30windows. Status is logged but success/residual/endpoint accuracy is
not a prerequisite to propagate. Reject claiming each window is certified
converged. Final predicted grid phase is frozen as next initial state, with hard
continuity/mass and exact chemical law; weights warm start and optimizer resets.
Errors can propagate/amplify despite conservation. Native terminal phase.809%/
.748% includes cumulative fitting/propagation at the tested horizon, not a
long-time guarantee; chemical defects persist. Independent residual/endpoint-
stability acceptance is a future candidate only, not silently added now.
Relation: confined-ch-global task retained as the same investigation; goal
updated explicitly to selected window route with all-field accuracy still open.

## 2026-10-28 — User requests global shared two-field loss balancing

User requests one full-horizon network with phi/mu heads, scale normalization
and stagger or GradNorm, on the original ten-wave T1.5 physical case. Existing
shared GlobalMixedNetwork uses one trunk/24 coefficients per physical head,
not sequential states; fixed-weight scaled mixed runs exist, adaptive/stagger
controls do not. Predeclare three NEW matched seed42 cold starts: fixed joint,
gradient-norm balance, loss alternation. Keep original validated reference,
rank24/shared64x4/modes8, known-IC-scale mu output.5, chemical-unit two losses
[(A+Pi0)^-1 r_phi/(M*.5), r_mu/.5], fixed full-horizon nodes, hard phase IC/mass,
ordinary FP64, SOAP5000/LR.001+LBFGS500. No chemical elimination or time windows.

Reuse project's corrosion gradient-norm balance (inverse whole-parameter L1
gradient norms, NOT original relative-training-rate GradNorm): refresh25,
alpha1, norm floor1e-6/ceiling1e6, weight floor1e-6/cap10000; stop weight AD.
Stagger activates phase/chemical losses alternately in25-update blocks for4000
updates, then1000 joint; all parameters remain shared/trainable with one optimizer
state. It is loss alternation, not a frozen-field block solve. No compounded
bias/active-mask state. Refinement is joint in every arm; adaptive arm freezes
final positive weights for a consistent L-BFGS objective. Log parts/weights/
active masks/norms and exact phase/chemical/joint update counts. Mathematical
PDEs/normalization stay as independently checked mixed tests; check new gradient
recurrence/masks/frozen weighted objective with focused independent tests before
three serial full runs. Reference labels remain monitoring/checkpoint selection
only. Preserve selected window fallback and all old checkpoints/defaults.
Relation: confined-ch-global; new active sub-study, not a default promotion or
SOAP investigation. No Git authorization.

## 2026-10-28 — Add one raw-residual normalization guard control

Three matched global shared-head controls complete; fixed/gradient_norm/stagger
common phase55.88/63.63/68.83%, all poor. Independent actual loss reconstruction
passes; gradient norm reduces normalized chemical loss .03038 ->.00002972 while
evolution rises .02053 ->.20032. All three retained the older Neumann-inverse
spatial metric. Do not attribute their failure to every two-head/GradNorm scheme.
Add ONE raw-residual+gradient_norm control, same network/IC/reference/budget,
with explicit evolution_scale100 (rounded known-IC native phi_t RMS99.655) and
chemical_scale.5 (known-IC mu RMS.4886). Losses are mean[(phi_t+M A mu)/100]^2
and mean[(mu-beta(phi^3-phi)-eps^2 Aphi)/.5]^2. No inverse spatial metric or
future target scale. Extend optional validator/loss scale, independently check
the raw residuals/parameter derivative and unchanged legacy mixed case, then
fresh5000+500. It changes residual norm relative to first three, not physics.
Preserve first-three identical57-source/initial/time records; fourth snapshot
records later optional-loss source change separately, no four-way source parity
claim. No defaults/Git/reference changes. Relation: confined-ch-global.

## 2026-10-28 — Four global shared-head controls fail to improve complex CH

Complete fixed/gradient_norm/loss-stagger controls on original ten-wave T1.5:
common phase55.8807/63.6294/68.8259%, terminal62.6196/71.5108/67.2824%; native
mu67.73/147.12/68.14%, terminal277.33/475.95/348.65%; trainers265.60/293.13/
282.42s. Later raw-normalized gradient control gives55.7275%/64.2271%, native
mu104.09%/364.33%,113.81s. All5000+500, identical initial parameter files.
Best-phase checkpoints do not rescue accuracy. No promotion over prior global
phase-only17.985%/29.368% or windows3.91%/5.75%.

Actual SciPy reconstructed objectives equal logged scalars; final/best CPU
replays max phase7.12e-15/mu1.89e-14. First-three57source files/full time arrays
identical; later raw changes only optional loss/validator/README/new config,
not network/train/balancing/operators. Adaptive refresh200times and stagger
2000/2000/1000 counts verified. First-three norm bounds/weight caps not active;
raw hits phase weight cap3times, recorded separately. Gradient balancing reduces
chemical loss .03038 to.00002972 but evolution rises .02053 to.20032; learned
mu consistent with wrong phi can still be physically inaccurate. Stagger's
smaller scalar does not imply smaller field error. Dense energy rises persist.
Do not infer a universal impossibility of global/shared-head/GradNorm methods.
Loss alternation is not a frozen-field stagger solve; project gradient balancing
is not original relative-rate GradNorm. Preserve these limits and all controls.
Selected window fallback remains; no additional blind seed/step/weight sweeps,
reference/default/history changes or SOAP investigation. Relation: confined-ch-
global; requested experiment sub-study complete, all-field accuracy still OPEN.

## 2026-10-28 — User makes verified complex CH time windows the CLI default

Explicit user request: retain time-window route and make it default. Default
train.py now selects existing train_coarsening_windows (original ten-wave T1.5,
30log windows,5000SOAP+500LBFGS total, FP64 ordinary); solver.py defaults to the
same physical/reference config. Keep train_base as the explicit legacy simple
foundation: changing it would cascade into coarsening and every research preset
or introduce an import cycle. No physical or numerical parameter retuning.
Canonical train entry resolves a blank window run_name to a timestamp plus
nonlocal-windows on a copied runtime config; direct window trainer retains its
explicit-name requirement. Existing named runs/checkpoints and loading unchanged.
README quick start/legacy commands, DEVELOPMENT exception, project overview and
artifact default/legacy metadata updated. No new training, FEM, SOTA/all-field
accuracy guarantee or Git action; all previous experiments retained. Verify real
CLI default resolution, window dispatch/name handling with mocked trainer,
existing31 config schemas/reference and archived selected trajectory. No expensive
unchanged numerical suite required for this entry/default change.
Relation: confined-ch-global; explicit new default supersedes historical notes.

Delivered/verified: real no-config CLI/default historical-strategy parity and
window dispatch (mocked to avoid training), automatic copied-config name and
explicit-name preservation, explicit legacy CLI/reference, solver parser default,
all31schemas, strict reference/selected30-window trajectory and docs/index/diff
checks pass. Numerical strategy unchanged; no full training/FEM rerun needed.
Default switch complete; remaining chemical/global accuracy limitations deferred,
not claimed solved. No Git action. Records: archive/chwindow-default-selection.json.

## 2026-10-28 — Explicit switch to random-interface electropolish operator

User selects electropolish neural operator, referencing PI-CViT cvit.py, and
requests repository style plus shared-space tensor split. Mark completed CH
default work inactive; retain all its unresolved limits. Prototype the same KKS
PDE/graph on a distribution of existing SDF rough profiles, with disjoint runtime
IC IDs and no positive-time labels in the physics objective. Preserve single-IVP
CLI default and checkpoints; opt in through train.py. Use PI-CViT-inspired patch
encoder/cross-attention; arrange expensive spatial condition decoding before
pointwise temporal FiLM so it can be reused exactly across all times. This is a
separable variant, not an assertion of equivalence to upstream time-dependent
cross-attention. Simpler pooled-condition FiLM is an explicit comparator, not a
claimed universal improvement. Validate cached/uncached outputs and time/parameter
AD before training and independently refine held-out same-graph ODE references.
No future-interface geometry, reference labels, new PDE or Git history operation.
Relation: electropolish-neural-operator.

## 2026-10-28 — Random-interface references exceed old liquid-map bound

First two independently refined random-interface graph references have positive
q maxima .00298/.00148, i.e. c_L>c_Le. Old sigmoid KKS map artificially enforces
q<=0 when c_Se=1 and cannot represent these targets. Do not alter reference or
clip it. For the NEW operator use explicit concentration_map=linear_liquid:
phi=(1+tanh(z))/2, c_L=c_Le*s with unbounded network s, c=c_L+dc*h(phi).
This retains KKS mixture algebra and the same physical phi/c PDE; removes only
an artificial output bound. Original single-IVP default/checkpoints unchanged.
Known local input features remain prescribed phi0/c0, not evolved labels.
Check physical residual/time/parameter AD independently and report c_L/q and
physical ranges; no assumption that total-c constraints follow automatically.
Relation: electropolish-neural-operator; no SOAP or physics/reference retuning.

## 2026-10-28 — Public operator config follows arch/data ownership

Move neural-operator model dimensions/conditioning under c.arch, leaving dataset
family/image shape/action under c.operator. The first two pilot processes already
captured the initial all-in-operator experimental schema. Preserve their exact
saved configs/source/checkpoints unchanged. Private _build_network now accepts an
explicit architecture record and image_shape; archival replay passes the saved
operator record explicitly, new training passes c.arch. No implicit schema or
numerical fallback, state conversion, field values or artifact relocation. Check
new/public-template versus saved pilot-template equality and canonical dispatch.
Relation: electropolish-neural-operator; configuration ownership cleanup only.

## 2026-10-28 — Keep FP32 trained-attention replay limits explicit

Both2000Adam operator pilots complete. GPU replay with saved highest-matmul
policy recovers cross fields exactly and film within6.26e-7. A default-policy
GPU probe was wrong arithmetic; retain its log, use saved policy. Even with
highest, CPU FP32 cross fields differ by1.62e-3 and shared-vs-repeated-query GPU
raw outputs by~.00233; film CPU gap1.43e-6. Aggregate cross phase pooled/terminal
changes only~2.3e-5/9.9e-5 absolute. Do not silently label strict pointwise CPU
probe passed or infer a code/PDE defect. Small random FP64 split/time checks pass.
For trained-network reuse, record FP32 differences explicitly and verify the
algebra again using promoted trained weights/inputs inFP64; timing remainsFP32.
No production arithmetic/normalization retuning or SOAP investigation. Store
per-backend outputs/metric differences and avoid bitwise/batch-invariance claims.
Relation: electropolish-neural-operator.

## 2026-10-28 — Electropolish operator prototype and two pilots delivered

Two matched2000Adam original-physics pilots complete: mean held-out phase pooled
cross17.185%/FiLM17.462%, terminal13.305%/11.936%, vs frozenIC47.721% terminal;
trainer245.682/160.897s. Same16train/4test,5s,55common initial arrays,14of15exact
sources; sole snapshot delta fixes initial new-CLI return-dict/absl exit1. Cross
trainer finished/saved despite wrapper code; film and final c.arch width8/seed2026
one-update smoke exit0. Existing single-IVP defaults unchanged. Six references
max refinement1.93e-8; no positive-time labels or test checkpoint selection.
Three distinct focused numerical checks and real canonical/template/provenance
checks pass; retain failed harness/probe logs. No universal architecture ranking.

Spatial cache forward+timeJVP gains1.162x/1.108x on1024x4, excluding PDE/optimizer.
Trained promotedFP64 shared/paired values and JVP exactly equal in both cases.
FP32 cross batching relative gaps2.28e-4/1.62e-4 remain; CPU physical gap.00162,
aggregate phase drift<.01percentage point. GPU saved-highest cross exact/film
6.26e-7; CPU film1.43e-6. Strict cross CPU field probe is NOT passed. Do not hide
it, change production arithmetic or overstate the speedup. Early excessive
roughness smoothing and freeDq~.77-.81 show remaining physics-fit limits.

Archive requested prototype task with direct paths/raw evidence, scientific
figures, README/DEVELOPMENT/index and idle-state resume. Future5000SOAP or joint
geometry/time FiLM are proposals only, not queued; deferred SOAP issue untouched.
No Git history action or old artifact migration. Relation: electropolish-neural-
operator COMPLETE as prototype, accuracy research remains open on user request.

## 2026-10-28 — User requests fixed single-interface CViT fitting control

Clarify previous training used16interfaces with2conditions/update and vmap/mean,
not one input. User authorizes initial single-sample test. Predeclare source
training index0/B1, same cross-attention/Adam2000/LR.001/seed42/5s/FP32highest/
PDE/IC/BC/graph and sampling sizes; new cold start, not resume. Reuse strict
existing dataset/reference unchanged. Add explicit optional operator.training_
indices: absence uses entire source train partition; present tuple is a unique
nonempty subset of training IDs, never test IDs. Preserve absent-option random
schedule. Report selected input as train, excluded source-train monitors as
unused_train, independent tests as test. Compare sample0 to same sample0 of prior
16-input run, not its test mean. One input changes condition batch/optimization
objective/work, not a pure generalization ablation or proof of NO generality.
No blind optimizer sweep, math/reference/default/Git changes. Relation:
electropolish-operator-single.

## 2026-10-28 — User requests optimizer alignment and online input sampling

Established electropolish PINN usesSOAP5000/LR.001; earlier operator pilots used
Adam2000. Fixed-inputAdam2000 now complete at phi2.483%pooled/3.387%terminal.
User asks optimizer choice, retains single-input test first, then explicitly
requests online sampling from continuous initial-interface space, B8/16 as memory
allows. Run one matchedSOAP2000 fixed-input control before selecting optimizer.
Online extension will draw continuous amplitude/frequency/phase coefficients each
update, not replay a finite seed list. Keep PDE, known SDF definition, graph and
held-out reference bank; declare any initial-profile validity rejection explicitly.
B8 first; measure actual memory. Preserve prior experiments/defaults/precision
limits and reject generalization claims from fixed-input fitting. Relation:
electropolish-operator-single, continued scope with authorized online stage.

## 2026-10-28 — Continuous online SDF distribution and validation declared

Online input triples draw a in[.3A,A), f in[f_lo,f_hi), phase in[0,2pi), the
existing six-mode family. Fixed4B candidates/update, accept firstB whose2000-
vertex profile lies strictly within(.005,.495). This explicitly conditions the
input distribution on staying inside the physical domain; no amplitude clipping,
finite-seed-bank replay or future-solution prior. If valid_count<B fail before
any optimizer update; no padded sample silently used. GPU JAX SDF preserves the
existing2000vertex/±16segment query formula; nearest segment indices and grids
precomputed per fixed-shape spatial pool. Independent NumPy SDF identity and
fresh/replayableB8/range/BC tests pass (2tests5.56s). No parameter AD through
random target construction; time JVP still only in field decoder. Reference
bank used only for monitoring/test under online mode; no train-L2 label for it.
Plan explicitonlineB8/5000 baseline after optimizer control, record coefficient
triples per update and allocator peak at first/25th/final updates. Relation:
electropolish-operator-single continued; user authorized online stage.

## 2026-10-28 — Choose Adam for the first online operator baseline

Matched single-input2000 controls complete: Adamphi2.4829%pooled/3.3870%terminal,
SOAP4.1869%/3.2136%; c2.9651%/4.0312% vs4.9412%/3.7003%; trainer237.26/387.33s.
Both sample0/B1, same initial arrays/model/PDE/time samples pending final parity
check. SOAP slightly better terminal, worse pooled and higher compile/runtime;
not a universal optimizer ranking or statement about establishedSOAP PINN.
Select Adam/LR.001 for onlineB8/5000 as the clearer inexpensive baseline; retain
SOAP as explicit override and both results. Profile actual peakmemory, never
change batch silently. User authorized continuous-online second stage. No SOTA/
physics/default/Git or SOAP implementation changes. Relation: ongoing task.

## 2026-10-28 — Fixed-input and continuous-online controls completed

All three new cold starts exit0. Fixed-inputAdam/SOAP2000 use sample0 at every
actual update and73identical initial arrays; onlyoptimizer/name differ. Same-
input old16-case phi21.538%pooled/15.888%terminal falls to2.483%/3.387%Adam or
4.187%/3.214%SOAP. Not an isolated condition-count ablation (B changes), nor NO
generalization or universal optimizer ranking. Preserve Adam online baseline.

OnlineB8/5000 generates40000distinct actual coefficient vectors, not a finite
training bank. Minimum31/32candidates pass declared profile bounds; no fallback
or batch reduction. Fourheldout phi17.748%/12.355%, c19.317%/14.029%,326.71s;
early shape/transport accuracy remains open. Prior finite pilot has different
budget/batch/distribution, so no pure online-accuracy-gain claim. Peak active
JAX2.15GiB, pool5.01GiB, observedNVML~5.3GiB on reported48GiB; B16 not measured.
GPU final replays all within1.43e-6; independent fields/actual-input use and
32NumPy height checks pass. New subset RNG/exclusion test and two independent
continuousSDF/fresh-batch tests pass. Existing numerical core/source/read-only
reference bank/defaultPINNSOAP retained. Save raw logs, source/config/checkpoints,
actual coefficients/sampled IDs, scientific curves/fields and index/README.
Archive current task; no further training/optimization or Git operation queued.
Relation: electropolish-operator-single, extended online stage COMPLETE.

## 2026-10-28 — Diagnose online electropolish equation balance before changing training

User authorizes AC/CH dominance, gradient-conflict and concentration diagnosis
after inspecting unseen-interface16 fields. Keep the completed onlineB8/5000
Adam final checkpoint, PDE, sampler, references and all defaults unchanged.
Analyze recorded five-part losses/weights; supplement absent gradient history
with explicitly labeled frozen-checkpoint probes, not inferred historical
gradients. Predeclare actual online batch iterations0,1249,2499,4999, retaining
the original coordinates/time draws and comparing stale saved-final versus
newly proposed inverse-L1 weights. Inspect initial checkpoint on batch0 as an
initialization control. Compare heldout16 and all four heldout fields with
independent SciPy graph concentration transport, phase-interface roughness,
and physical RHS terms. Gradient directions/caps alone cannot establish unique
causality; no optimizer sweep or training modification until evidence warrants
it. Relation: electropolish-operator-balance diagnostic.

## 2026-10-28 — Frozen online diagnostics do not support persistent AC/CH dominance

Same-source initial/final replay on actual predeclared batches0/1249/2499/4999
passes; initial losses/weights reproduce logs. Last1000 logged AC/CH weighted
loss ratio median.467(range.119..2.376). Final AC/CH gradient cosines.010..119,
fresh inverse-L1 weighted L2 norms AC.877..1.233/CH1.289..1.645; no strong
negative conflict or orders-of-magnitude dominance on these probes. BC weights
cap1000 yet their weighted gradients stay relatively small. Saved-final IC
gradient norm share~7..8% versus freshly balanced~23..28% on these batches;
this illustrates stale stochastic weights, not reconstructed historical failure.

Four heldouts fit initial phi~1.17..1.63% but lose distinct roughness by t*.05.
At t*.25 model std(height)~.002 across all four, reference.0173..0480. Heldout16
terminal qL2.03414 yet DqL2.80704; independent SciPy action and GPU fields agree
with existing reference/checkpoint. This is shape/transport and condition-
retention failure; do not rank stagger as a remedy without a trained control,
or treat q value accuracy as transport accuracy. Dense early residual probe
and condition-spread quantification underway; no training/default/physics change.
Relation: electropolish-operator-balance, measured diagnostic evidence.

## 2026-10-28 — Supplement late-batch balance with near-initial-time diagnostics

The four predeclared actual batches all have t*>.27; their gradient balance
cannot rule out early conflicts. Independent dense time-JVP/SciPy graph checks
show [0,.05] holds49.81%AC/73.98%CH integrated absolute residual, with mean
residual18.85x/54.03x late time. Quadrature41->81 nodes per interval changes
integrals<=.508%, below the predeclared3% gate. Ensemble phi spread prediction/
reference changes102.93% at0 to6.03%at.05/.943%at.25/.447%at1 (only four heldouts).
Add explicitly non-historical final-model gradient probe using actual batch0
geometry/conditions and declared times(.001,.003,.005,.02), near the observed
early residual peaks. Preserve original four probes and distinguish this
supplement from recorded training times; no optimizer/model update or new
reference. Relation: electropolish-operator-balance diagnostic scope refinement.

## 2026-10-28 — Early frozen probe exposes PDE versus initial-data conflict

Supplemental early batch0 probe exits0: AC/CH cosine+.92657, versus IC-.59619/
-.52807. Early AC/CH L1 losses3.889/4.172; fresh balancing gives weighted L2
12.126/13.169 and IC9.763 (IC hits1000cap). Even with fresh weights, IC cosine
with the combined gradient is-.21081; with saved-final weights it is-.55551 and
IC contributes only.70% of sum of gradient norms. Thus early conflict is between
coupled PDE improvement and maintaining IC, not AC against CH, on this frozen
probe. Negative total-gradient IC alignment means an infinitesimal negative-
gradient step increases IC loss; Adam's actual state/direction is unavailable.
Do not claim the causal optimizer trajectory or a proven remedy. Prefer a
future explicitly controlled early-time sampling/condition-retention experiment
over assuming AC/CH staggering solves this failure. Finish as diagnostic only,
retain raw evidence and all defaults; no training or Git history change.
Relation: electropolish-operator-balance, acceptance achieved pending record checks.

## 2026-10-28 — Online balance diagnosis completed and archived

All diagnostic processes exit0; six-source/actual-coefficient parity, initial
loss/weight replay, weighted scalar-gradient linearity, four GPU field replays,
dense temporal quadrature, gradient-matrix/finite-array checks and strict
artifact JSON/syntax/links/figures/diff checks pass. Archive self-contained task
with scripts/raw JSON/NPZ/stdout and five scientific figures; update README
validation guidance, artifact index and dashboard(activeNone). Frozen probes
support early PDE/IC competition, loss of condition dependence and transport
error, not a unique causal optimizer trace or a validated correction. All
workers/GPU idle; no training, model/default/reference/Git history change and
no queued experiment. Relation: electropolish-operator-balance COMPLETE.

## 2026-10-28 — User requests shared causal training for online electropolish

Reuse existing per-time CausalWeightor compute_weights/update_eps, not a new
weighting law or window scheme. First matched B8/5000 Adam control changes
only causal weighting/state, retaining actual condition/time/spatial RNG,
model/physical losses/reference/default. Compute correctly normalized per-time
free-core MAE per condition before causal weighting; do not inherit legacy
masked-to-padded mean dilution. Stop weights in parameter AD. Separate AC/CH
weights use shared min(epsAC,epsCH) as legacy; update shared eps values with
batch-mean causal weights, reducing to legacy at B1. Keep IC/BC active and
record both physical raw and weighted losses/weights/eps. Per-time Nt4 uniform
sampling may still miss the narrow initial layer; do not bundle a hidden
sampling change or promise improvement. Independent checks precede canonical
train.py cold start, then replay errors/transport/input dependence. No shared
causal/PDE/default/reference/Git change. Relation: electropolish-operator-causal.

## 2026-10-28 — Matched online causal control completed without L2 improvement

Canonical causalB8/5000 Adam run exits0 in323.98s. Same73initial array leaves,
exact40000actual profiles/accepted counts and recorded time draws; config
diffs onlyloss.use_causal/run_name. Shared numerical/model/generator sources
match; online preset source differs by one explanatory comment, AST equal.
Four heldout mean phi pooled/terminal baseline17.748%/12.355% -> causal17.932%/
13.105%; c19.317%/14.029% ->19.521%/14.802%. Unseen16 terminal q3.414->6.253%,
Dq80.704->88.266%; roughness still collapses. Keep causal opt-in, no promotion.

Independent51record stopped-prefix/weighted/raw-loss/eps/time-RNG audit passes,
final GPU replay max6.26e-7;73array/stream/config/source/physical-map parity passes.
Three numerical/step/noncausal-gradient checks and corrected config rejection
check pass; harness-only static-function/ConfigDict fixture failures retained.
Initial byte-parity audit failed on a comment; record explicit AST exception,
never silently drop numerical source checks. No PDE/reference/architecture/
shared-causal/default/Git change or seed/stability claim.

Observed limit: per-time causal sorts only4sampled times;84.31%of51logged batches
contain no t*<.05, median earliest.1932. No persistent per-time residual memory
or IC prefix exists in this reused rule. Final epsAC1.61051/epsCH100, effective
min1.61051; causal weights are active, late-time mean weights~.65AC/.72CH in
last1000 logs. A future explicit early-covering temporal sampling control may
address this limitation but is a separate change, not a measured benefit here.
Finish and archive this requested causal comparison; no further sweep queued.
Relation: electropolish-operator-causal complete pending final record checks.

## 2026-10-28 — Causal operator integration and comparison archived

Final changed-module syntax/whitespace, saved/current source parity, strict
JSON, finite model fields, recurrence/time-stream/initial/GPU replay records,
scientific PNGs, task links/index/archive and git diff checks pass. Four focused
checks are covered by the numerical/step/regression and separate corrected
config commands; raw harness/comment-parity failures remain documented.
Archive task, mark dashboard activeNone, keep opt-in causal preset and measured
negative comparison visible in README/index. No second sampling control, default
promotion, additional training, shared-causal modification or Git history action;
all workers/GPU idle. Relation: electropolish-operator-causal COMPLETE.

## 2026-10-28 — User redirects diagnosis to conditional training and IC distance

Accept that observed early residuals/causal batch coverage do not establish
sampling as the root cause. Existing single-input CViT fits with uniform Nt4;
freeze sampling/physics/defaults and inspect training/condition dependence.
IC uses signed minimum Euclidean distance over33nearby segments of2000vertex
profile, with y-f(x) used only for sign; it is not globally exact SDF. Quantify
that approximation against exhaustive search without silently changing IC/ref.
Predeclare source0/1, heldouts16..19 and first four actual online profiles for
distance audit; condition image/local-feature swaps0/1 and16/17; per-condition
AC/CH/IC gradients of frozen online final batch0 at recorded and explicit early
times. Add one two-fixed-input(0,1)/B2/2000Adam/uniform-time cold start using
canonical train.py and existing reference bank; compare existing same-input
single/16-case controls with exposure/batch limitations. No stratified sampling,
new equation/reference, optimizer sweep, default promotion or Git change.
Relation: electropolish-operator-training.

## 2026-10-28 — Distance approximation and two-input control narrow the diagnosis

Exhaustive1999segment comparison on ten declared profiles passes current-window
initial-field replay<=3e-7. Six bank phase differences from global SDF.14..1.28%,
vertical-gap versions1.01..4.15%; do not call existing33segment search exact SDF
or silently regenerate physics. Two-fixed-input uniformNt4/2000Adam exits0 in
220.2s: same source0phi12.547%/7.240% vs fittedsingle2.483%/3.387% and prior16case
21.538%/15.888%. This is a multi-condition fitting issue under current schemes,
not evidence that layered sampling is necessary. No isolated count effect is
claimed across B/exposure changes. Frozen final batch0 AC/CH individual gradient
mean retains98.5/98.6% of mean norms (early85.8/89.3%); high positive inter-input
cosines contradict strong cancellation on these probes. Finish condition-path
sensitivity/head audits before attributing the collapse to architecture or optimizer.
Relation: electropolish-operator-training, measured intermediate evidence.

## 2026-10-28 — Local-IC query shortcut requires a trained ablation

Frozen online16/17 image-only swaps change phase by~.005%of true input difference
at0/.0276%at.25, versus local-IC-only104.38%/1.152%. Two-trained-input model
also largely ignores images (.197%at0/.224%at.25), fits IC via local features.
Encoder gradients are nonzero; no stopped-AD/frozen-parameter bug identified.
This is a concrete representation/training shortcut hypothesis, not a proven
cause from frozen probes alone. Add opt-in arch.local_input=zero to zero ONLY
query-local feature channels, preserving all true IC targets, image data,
model parameter leaves/init and physical losses. Explicit initial mode retains
current strategy; old saved architecture without this optional field retains
legacy initial mode. One matched two-input/B2/2000Adam/uniform-time cold start
tests this single change; no SDF/reference/sampling/default strategy change.
Focused supervision-preservation/inference test before training, and replay
must use saved option. Relation: electropolish-operator-training diagnostic ablation.

## 2026-10-28 — Removing local-query IC shortcut improves matched two-input fitting

Zero-local two-input/B2/2000Adam/uniform-time run exits0 in254.04s. Mean fitted
phi pooled/terminal9.470%/5.920% ->2.601%/2.704%, with true IC supervision and
all physics/sampling/initial arrays retained. This supports the shortcut
hypothesis, but four heldout phi24.375%/15.808% remain poor after only two
training inputs; do not extrapolate fitting to operator generalization.
Prescribed finite-window SDF is unchanged; documentation now says approximation
explicitly. Launch one matched continuous-onlineB8/5000Adam zero-local control
on the ORIGINAL40000profile stream to validate the same intervention at operator
scale, using canonical train.py/online config and explicit arch.local_input=zero.
No causal/stratification/initial hard constraint/optimizer/default promotion,
reference regeneration or Git change. Relation: electropolish-operator-training,
positive diagnostic ablation extended to matched online validation.

## 2026-10-28 — Same-stream online image-only conditioning improves physical accuracy

UniformNt4/onlineB8/5000Adam zero-local control exits0 in315.83s. Four unseen
mean phi pooled/terminal17.748%/12.355% ->5.573%/4.372%; c19.317%/14.029% ->
6.452%/5.124%. No causal, stratification, hard IC, modified SDF/PDE/reference,
optimizer change or extra budget. Fitted pair0 image-only swap response is98.7%
of true initial difference and92.5%at.25, versus original~.2% image response;
two-input fit reproduces single-PINN-like accuracy after removing local shortcut.
This controlled intervention supports a conditional-training shortcut as a
major contributor, without proving universality or seed stability. Default
initial mode stays unchanged as predeclared; zero is explicit reproducible
best measured online control. Finish same73arrays/40000profiles/config/source/
field/transport audit and archive. Relation: electropolish-operator-training.

## 2026-10-28 — Conditional training/IC diagnosis completed with verified improvement

All three new controls and frozen/audit workers exit0; exact73initial arrays/
40000online profiles/config delta, source executable parity and six final GPU
field replays<=2.33e-6 pass. Independent Dq at unseen16 improves80.70->17.79%;
phase input variation at.25 recovers80.36%of reference. Two supervision/legacy
tests pass, exhaustive IC check and within1%separate/B8 gradient check pass;
final syntax/strictJSON/finite-field/PNG/links/index/current-source/diff checks
pass. Preserve the successful zero-local option, original initial default and
all old runs; archive task/results/configs/figures and mark activeNone. Explain
windowed signed-distance approximation candidly; no initial/reference numerics
changed. No causal/layered sampling/extra budget/Git history action or queued
optimization; all workers/GPU idle. Best measured online meanphi5.573/4.372%
remains a one-pair result with harder-case and seed-stability limits. Relation:
electropolish-operator-training COMPLETE.

## 2026-10-28 — Freeze operator before expanding to64 independent test interfaces

User requests training cost, a larger64or100 test set, and local AD comparison
context. Choose64 fresh profiles, predeclare identities before solving, retain
the six-mode continuous marginal law conditioned on the same2000-vertex height
acceptance as online training. Existing seed-defined IC is preserved; no new
distance formula. Freeze final image-only checkpoint, no test-based selection.
Validate all references with original coarse/fine tolerances, report per-input
and aggregate errors/dispersion. Four CPU processes, one BLAS thread each,
separate direct-path dataset. Current operator trainer has no local AD branch;
explain encode-once feasibility and unmeasured derivative/parameter-gradient
cost rather than asserting a speed ratio or ordinary PINN timing transfer.
No local full training, defaults, old artifacts or Git history changes.
Relation: electropolish-operator-test64.

## 2026-10-28 — Bound the local operator cost comparison to an explicit benchmark

While64references solve, measure nonlocal versus coordinate-AD physical PDE
loss plus parameter gradient at the same B8/Nt4/free-core queries. Share the
encoder inside parameter AD, compute coordinate Hessian traces with directional
JVPs (not a dense cross-query Jacobian), and omit nonlocal halo for local AD.
Check directional derivatives against single-query Hessians. Report compilation
and synchronized warm timings separately; no IC/BC/optimizer/adaptive-balance or
full local-training accuracy/speed claim. This sharpens the user's cost question
without introducing a production local PDE/BC/reference branch.
Relation: electropolish-operator-test64.

## 2026-10-28 — Larger frozen test passes; local component cost is comparable

All64fresh profiles/reference refinements pass (maximum4.60e-8). Meanphi
pooled/terminal4.506/3.502%, p906.909/5.850%, worst10.541/8.210%; meanc5.323/4.163%.
Keep this separate from old four-input mean5.573/4.372%; same frozen final
checkpoint, no training gain/seed-stability/new distribution claim. References
797s/fourworkers, cold evaluation26s(~24sJIT), warm complete trajectory2.23ms.
Existing training5000Adam/B8/315.8s is unchanged; large bank is final-test only.
Directional coordinate-Hessian versus full single-query check passes3.30e-16;
PDE value+parameter-gradient warm medians NL7.62ms/AD6.99ms, same245freecores,
2453halo versus245local queries. No clear AD slowdown; halo/AD costs can offset.
Nonlocal warm timing overlaps CPU solvers; local follows their exit, and its
compile wall includes an explicit temporary process pause. Retain raw evidence;
do not rank an8%difference or compare pure compile costs/full training/accuracy.
No production local branch, new BC/reference formulation, default promotion,
checkpoint modification or Git action. Archive validated probes/results;
dashboard activeNone and all workers idle. Relation: electropolish-operator-test64 COMPLETE.

## 2026-10-28 — Preserve incompatible rough initial fields in full operator comparison

User explicitly retains physically meaningful endpoint slopes and authorizes
the original-case local/nonlocal cold starts. Do not redesign ICs for a cleaner
comparison. Local parabolic evolution has positive-time Neumann closure and
an initial boundary adjustment; impose no Neumann loss at t0. Add an opt-in
local_ad operator path, same image-only model/initial arrays,40000profiles,
times/core/IC draws,Adam5000/B8. Explicit sixth normalized phi_n/q_n loss closes
side walls; nonlocal keeps five terms and pair closure. Report this necessary
objective difference. Use final checkpoints only, common64graph targets and
independent local FD101targets with original time tolerances; predeclare space
refinement/extra-early indices0,21,42,63 at201/401 grids. Do not silently call
finite-horizon pair boundaries classical Neumann or infer stable ordering from
one pair. Serial GPU timing, CPU SciPy reference work only, no IC/reference
replacement/default promotion/optimizer sweep/Git operation.
Relation: electropolish-operator-local-comparison.

## 2026-10-29 — Separate phase invariance from concentration reference diagnostics

Original localFD101test42 reaches c1.000019071 and fails the inherited global
0..1range heuristic;63other101and3of4FD201complete. Total c has no unit-interval
maximum principle: at c=1 on an interior patch and a maximum of h(phi),
c_t=-N_CH*dc*Laplacian h(phi)>0. Independently check this counterexample against
the physical RHS. New operator_reference validates finite fields and AC phase
range, records concentration extrema without clipping or an invented c cap.
This matches the already documented unrestricted linear-liquid operator map;
equations/IC/BC/time-refinement tolerances are unchanged. Original graph targets,
legacy solver and loaders are untouched. Retain failed raw records and all
validated partial references; an explicit --resume mode will check and reuse
them, rather than silently rerunning or skipping failed inputs.
Relation: electropolish-operator-local-comparison reference validation.

## 2026-10-29 — Interpret matched operator timing and boundaries separately

Both original-IC5000Adam/B8cold starts complete with exact73initial arrays,
40000profiles and time/core/IC/BC samples. Nonlocal/local process368.35/693.03s;
first update223.35/533.87s, warm mean16.71/19.35ms. Report compilation separately
instead of transferring the1.88x cold-start ratio to steady updates. Reference
workers were stopped throughout both training timings, then resumed. Common
localFD10164meanphi pooled4.427/8.595%, terminal3.176/5.498%; common graph gives
the same ranking. Local normal RMS is smaller despite worse early side fields,
so do not call pair closure exact classical Neumann or infer a unique boundary
mechanism/stable seed ordering. Keep final checkpoints/no test selection and
existing defaults. Last FD401/interface42 reference was interrupted during the
service interruption; explicit --resume validates75outputs and fills only the
missing one. Earlier automatic approval review failed due to exhausted usage,
not an unsafe-action finding; resumed user authorization permits retry after
tools are available. Relation: electropolish-operator-local-comparison.

## 2026-10-29 — Complete matched operator comparison with refined common targets

Last FD401/interface42 solve completes on explicit resume; all76coarse/fine time
checks pass, maximum2.583e-8. On declared4inputs, FD201->401pooledphi differences
.068..076%; againstFD401 mean NL/localphi5.065/8.773%, terminal2.945/4.886%,
early side3.829/10.336%. Thus commonlocal64ranking survives refinement on this
subset; do not call all64continuum-converged or extrapolate training seeds.
Nativegraph/FD401pooledphi.56..1.01% remains a finite-horizon discrepancy.
All64/refined4field norms/reference gaps/aggregates/normals/input/source checks
and76reference BC/range/time gates independently pass; total c max1.00031175
is recorded unmodified, consistent with its no-maximum-principle derivation.
Retain optional local_ad/six-loss control and existing default settings. Archive
62new task artifacts without overwriting old records, update README/DEVELOPMENT/
artifact index and mark activeNone. CPU/GPU workers complete; no queued work,
new optimizer sweep, IC flattening, checkpoint selection or Git history action.
Relation: electropolish-operator-local-comparison COMPLETE.

## 2026-10-29 — User authorizes publication of accepted current results

Commit/push is explicitly authorized in this turn. Preserve the coherent
accumulated confined-CH/electropolish implementation and archived results since
dev728e5b9, including documentation and agent navigation updates. Stage only
repository files; external artifacts keep direct paths. Inspect syntax/strict
records/whitespace and existing numerical-verification evidence; do not rerun
unchanged expensive studies. Use dev commit, regular merge into main, push
origin main only, then verify remote equality and clean worktree. Reject force
push, history rewriting, dev publication or default retuning as unnecessary.
Relation: phasefield-results-publication.



## 2026-10-29 — Normalize publication whitespace without changing results

Staged inspection covers823files and reveals trailing spaces in generatedSVG/
stdout plus one extra PythonEOF line. Normalize20files only in whitespace;
independent PythonAST/SVGtree/attribute and whitespace-free text equality pass.
Numerical source/field values and previous verification evidence are retained.
155Python syntax/260strictJSON/100JSONL format checks pass. Archive publication
preparation record with branch history as the authoritative delivery receipt;
verify main remote refs after the authorized regular merge and push. No extra
training or unchanged expensive test suite is warranted by whitespace cleanup.
Relation: phasefield-results-publication.

## 2026-10-29 — Start 3D random-ellipsoid melting operator

User requests online random initial melting shapes and3Dconditional encoder
with memory validation. Retain single-IVP defaults/physical PDE and validated
IC-only latent residual; input volumes condition the encoder, spatial work is
shared across all times. Begin semiaxes.24..36, centers.45..55, Haar rotation,
1x32^3input/4^3patches/512tokens/width48, core256/Nt8. Measure B8/B16training
peaks explicitly before selecting batch. Use Euclidean signed distance, checked
Lagrange-root/axis degeneracies against Eberly/SciPy; reject implicit radial
distance mislabeled as SDF. Rotated/shifted ellipsoids require full-cube direct
references, not sphere analytic motion or octant symmetry. Preserve old2D
parameter leaves/outputs and external artifact paths. Local dev only; no new
commit/push authorization. Relation: icemelting-random-operator.

## 2026-10-29 — Stabilize exact ellipsoid distance at near-axis queries

Independent geometry checks expose a fixed-bisection conditioning issue when
rotation leaves a smallest-axis coordinate~machine epsilon. A tiny Lagrange
root cannot be resolved relatively by56iterations; direct q_min/root then gives
large projection error. Reconstruct the minimal-axis projection norm from the
ellipsoid surface constraint for the small-root branch, an equivalent identity,
without a geometric distance floor or radial surrogate. Unchanged sphere/
multi-start SciPy closest-point/rotation tolerances now pass.3Dtime/parameter
AD and independently derived graph stencil tests also pass. Retain failed raw
records and original single-IVP arithmetic. Relation: icemelting-random-operator.

## 2026-10-29 — Choose B16 after measured volumetric training memory

Both8-update probes use actual128^3graph,512input tokens,1788core/halo queries,
Nt8, full parameter backward and Adam. Peakactive/pool B8 .625/2GiB, B16
1.331/4GiB;7warm update means14.811/21.759ms, sampling2.567/3.294ms. Select
B16for this new opt-in operator, keep single-IVP default. Do not equate active
allocation to driver usage or short timings to long-run benchmarks. B8CLI
initially exited1because a returned dict reached absl; corrected call/None
return and B16canonical command exits0. Legacy2Darray/output/checkpoint and
FP32SDFchecks pass. Prepare10full-cube held-out references on CPU before fresh
GPU training, no sphere/octant target or future-field labels. Relation:
icemelting-random-operator.

## 2026-10-29 — Complete 3D random-ellipsoid operator pilot

Canonical fresh5000Adam/B16/Nt8run exits0 in300.57s full process;80000distinct
online ellipsoids, no future-field labels/test checkpoint selection. Peakactive
1.332GiB/pool4GiB, warm update22.43ms+sampling3.41ms. All10full128^3native
reference time gates<=1.422e-7;8testmeanphi pooled/terminal.2266/.0922%, solid
.6425/4.5017%, terminal solid-fraction error1.2133%. Report24^3diagnostic node
errors and128^2slice checks separately from reference integration grid; do not
claim full-grid/continuum/seed stability. Maximum late solidL210.59% remains a
concrete limit. Preserve original single-sphere defaults/checkpoints; selected
B16is only the new opt-in NO preset. Four new numerical tests, two2Dregressions,
legacy array/output/checkpoint, source/stream/reference/field/aggregate and
fresh GPUreplays pass. Archive scripts/raw outcomes/figures/direct artifacts;
README/DEVELOPMENT/index/memory updated, workers idle, no Git history action.
Relation: icemelting-random-operator COMPLETE.

## 2026-10-29 — Archive verified 3D melting operator delivery

All final AST/strict-record/whitespace/figure/link/direct-path/current-source
checks pass;38task artifacts archived without overwriting old outputs. Single
failed-test stdout trailing spaces normalized only, preserving every nonspace
character. Project dashboard activeNone; GPUidle1MiB/0%, no worker or queued
training. Preserve the successful first prototype and explicit late-solid/
diagnostic-grid limits rather than adding an unrequested optimizer sweep.
Relation: icemelting-random-operator COMPLETE, no Git history action.

## 2026-10-29 — Show randomly selected held-out melting trajectories

User requests several random results. Draw three uniformly without replacement
from the eight declared test inputs before opening scores; retain IDs5/9/2
and reuse saved final-checkpoint predictions. Prefer common phase/error color
scales and distinguish central128^2slice pictures from24^3diagnostic L2.
Replay original reference equality and independently calculate phase/solid
metrics; near-disappearance background-dominated phase L2 requires the solid
metric as context. Reject error-based selection, retraining and new checkpoint
selection for this visualization request. All three plots inspected; archive
selection/script/raw metrics and completed task. No Git history action.
Relation: melting-operator-random-samples COMPLETE.

## 2026-10-29 — Run a matched SOAP melting neural-operator control

User requests SOAP after clarifying the successful3Doperator used Adam.
Change only optimizer and output run name via canonical train.py flags; retain
5000updates/B16/lr1e-3schedule/seed42/ordinaryFP32/core+halo/hardIC/latent PDE
and the eight predeclared native-graph tests. Reuse the existing upstream
SOAP_JAX factory, default b1.9/b2.99/refresh5/clip100. Verify actual initial
arrays, shape/time streams and graph/source parity; compare physical phase and
late solid errors plus cold timing/memory. Reject test checkpoint selection,
optimizer retuning, reference regeneration and default promotion before
evidence. No commit/push authorized. Relation: melting-operator-soap.

## 2026-10-29 — Retain Adam after mixed SOAP melting control

SOAP5000/B16cold start completes normally in492.06s versus Adam300.57s.
All79initial arrays,24source files,80000actual shapes/40000time draws match;
config differs only optimizer/run name. Eight native-reference testmeanphi
pooled.2266%->.0785%, terminal.0922%->.1291%; terminalsolid4.502%->6.504%,
solid-fraction1.213%->4.016%. Early/intermediate accuracy improves, terminal
small-solid accuracy and speed worsen. Keep Adam opt-in operator preset
default and SOAP selectable through train.py; reject promotion based solely
on pooled phi or retrospective test checkpoint selection. Independent metrics/
reference identity, initial/source/stream audits and fresh GPUreplay<=9.54e-7
pass. One pair does not establish seed stability; deferred optimizer issue
remains deferred. Archive results/curve/scripts/task, update README/index,
clear dashboard; no numerical source or Git history action.
Relation: melting-operator-soap COMPLETE.

## 2026-10-29 — Treat local PDE as the melting operator accuracy target

User requests local FEM evaluation of existing checkpoints. Compare total
local-reference errors, retaining native-reference fitting errors and the
native/local gap as distinct diagnostics; their scalar norms need not add.
Start with previously randomly chosen held-out IDs5/9/2, not error-selected
inputs. Old sphere FEM derives epsilon from mesh.N, so do not silently reuse
it for fixed-physics ellipsoid refinement. Add an explicit independent
full-cube local weak-form solver with epsilon=.0225, same exact Euclidean IC,
natural zero-normal flux, grid/time checks. No retraining, changed operator,
checkpoint selection or speed-advantage claim from this evaluation. Preserve
old reference paths, mutually exclusive FEniCS/JAXGPU environments and Git
history. Relation: melting-operator-local-fem.

## 2026-10-29 — Rewrite canonical melting FEM from fixed PINO metadata

User explicitly rejects the old FEM implementation and requests a rewrite
with physical/interface parameters aligned to PINN/PINO. Replace solver.py
and solver_base.py with explicit saved-config/manifest loading, fixed epsilon,
full-cube consistent CG2 tetrahedral FEM and implicit-midpoint polynomial
reaction, natural homogeneous Neumann on all faces. Weak diffusion sign is
independently checked by a zero-normal polynomial; reaction by constants,
MPI query collection by a quadratic field, IC by existing saved arrays.
Use CG/Jacobi Newton solves with explicit tight tolerances, degree8quadrature,
no mass lumping or operator import. Move only JAX imports into JAX-specific
ellipsoid helpers so FEniCS can use the identical NumPy SDF without importing
JAX; preserve all numerical arithmetic. Predeclare spatial/time gates5e-4phi
and1e-2solid, and mesh levels24/32/48/64 before examining checkpoint scores.
Legacy solver source remains in historical run snapshots/Git; no old data is
overwritten. Relation: melting-operator-local-fem.

## 2026-10-29 — Use constant-matrix IMEX BDF2 for economical local references

The midpointN32pilot needs379s/200steps; cubic-mass/Jacobian reassembly is
unnecessary for this mild reaction time scale. Retain it as an independent
time-integrator control, and add standard SBDF2: implicit local diffusion,
explicit2G(phi_n)-G(phi_nm1), consistent CG2 mass and exact polynomial reaction
quadrature. BE/explicit-reaction startup supplies O(dt^2)initial error; verify
second-order temporal convergence independently on the homogeneous ODE. Reuse
constant mass/stiffness matrices, never lump the mass or change epsilon/PDE.
Primary source: Ascher/Ruuth/Wetton1995, doi10.1137/0732037, which analyzes
IMEX multistep reaction-diffusion methods and favors BDF damping over CNAB
in its reported regimes. Add explicit time.scheme=imex_bdf2; preserve midpoint
as a named option. All fixed spatial/time gates remain unchanged. Hardware
CPUquota12requires sequential12-rank solves despite96advertised cores.
Relation: melting-operator-local-fem.

## 2026-10-29 — User narrows local FEM evaluation to one input

After measured96-mesh719万DOF cost, user explicitly selects completing sample5
before expanding to3. Defer9/2; preserve all physical/refinement gates. Pause
only the orchestration parent viaSIGSTOP while its independent active MPI
dt.0025child continues, avoiding cancellation/recomputation and automatic
launch of deferred cases. Once child ends, terminate stopped parent and rerun
controller with explicit indices=(5,), reusing validated cached outputs. No
checkpoint/model/default or Git action. Relation: melting-operator-local-fem.


## 2026-10-29 — Extend explicit local FEM time refinement if needed

N96 dt.005->.0025 fails the unchanged phase/solid gates (max.2523%/1.7617%).
The independent homogeneous-ODE test establishes second-order SBDF2; another
single halving need not meet the.05% phase threshold. Before seeing dt.00125
results, extend the explicit list to.000625 as a conditional next level. Run
it only if the existing adjacent-step gate still fails. Retain all earlier
outputs/failures, one sample5 and one12-rank job at a time. Reject loosening
thresholds or treating a Richardson estimate as the declared adjacent-step
check. No checkpoint/training/default change. Relation: melting-operator-local-fem.


## 2026-10-29 — Accept current FEM accuracy for the reference-gap question

User explicitly accepts N96/dt.00125 results and says not to over-refine. They
clarify the primary question is native nonlocal versus local FEM reference
agreement, to decide whether operator optimization is necessary. Stop only the
unneeded dt.000625job and its pipeline before JAX stages; preserve cancellation
receipt and partial log. Use status=accepted_by_user, strict_refinement_passed
=false: original.05% slice gate fails at.0737336%, while volumephi.0294622%
and solid.547736% pass. Spatial maxphase.0377924%/solid.2136203%. Keep these
uncertainties explicit, do not relabel strict checks as passed. Primary report
is reference-gap by time/phase/solid/interface, model fits auxiliary; no operator
change or further FEM refinement. Relation: melting-operator-local-fem.


## 2026-10-29 — Retain native melting reference for current whole-field goal

User clarifies that late tiny-solid accuracy is not the current objective.
One-input native/local FEM pooled/terminalphi differences.1474/.1670% (slice
.3575/.5351%) support native reference for routine monitoring. Keep independent
local validation for finer model comparisons: fresh Adam pooledphi native/local
.2383/.1479%, SOAP.0709/.1861%, with error-field cancellation changing ranking.
Do not equate graph fitting error to local accuracy or scalar-add norms. No
operator optimization, training/default change or extra sample/refinement queued.
Archive accepted precision/raw failures/source/replay/fields; close task and
clear dashboard. Relation: melting-operator-local-fem COMPLETE; no Git action.


## 2026-10-29 — Render actual melting checkpoint isosurfaces

User requests three-dimensional rendered shrinking ice instead of slices. Reuse
previous pre-score random IDs5/9/2 and unchanged Adam checkpoint, evaluating
actual physical phi on a dense regular XYZgrid at intermediate times. Extract
phi=0 interfaces; do not animate a prescribed ellipsoid scale or add geometry
not predicted by the model. Keep fixed cameras/coordinate scales across time,
record mesh/time/source identity and render-only resolution. Use an isolated
optional rendering environment because training.venv lacks VTK/marching-cubes/
video tools; do not change project dependencies, physics or checkpoints. No new
FEM/training/Git history action. Relation: melting-operator-3d-render.


## 2026-10-29 — Switch melting display to publication-style scientific figures

User rejects the decorative ice-material rendering and requests paper-suitable
3Dplots. Keep actual predicted isosurfaces, replace specular material with matte
scientific shading, fixed orthographic axes and thin silhouettes; also provide
time-colored contour overlays. A display-only cutaway can reveal nested times
and must be labeled as a visualization crop, not changed physical geometry.
Export high-resolution PNG and PDF/SVG with vector labels/curves; dense filled
surfaces may be rasterized and must not be called fully vector. Reuse verified
meshes, no neural/physics/model changes. Relation: melting-operator-3d-render.


## 2026-10-29 — Close melting publication visualization without numerical changes

Actual96^3/61time checkpoint fields produce183closed interfaces; all three
geometric volumes decrease. Replay/IC/chunk and meshphi checks pass. User's
paper preference selects matte fixed-scale snapshots and vector3Dcontours;
retain explicitly labeled display-cutaway and decorative animation as alternatives.
Correct framebuffer refresh and per-triangle depth sorting, with draft issues
recorded; geometry/fields unchanged. Archive scripts/provenance/formats/media,
register direct data paths and clear active task. No new solver/reference,
training/default/seed or Git history action. Relation: melting-operator-3d-render
COMPLETE.


## 2026-10-29 — Publish validated NO presets and stop versioning generated outputs

User authorizes commit/push and requests SOTA defaults plus necessary-only Git
content. Electropolish generic operator preset still points to early finite-input
pilot; promote canonical operator preset to saved validated online image-only
AdamB8/5000, preserve historical preset semantics through explicit legacy base.
Melting retains AdamB16/5000 based on accuracy/cost/local-FEM compromise rather
than native pooled error alone. Keep canonical train.py single-IVP mode defaults.
Untrack generated docs/tasks media/arrays/checkpoints/HLO with local files and
external copies preserved; retain code/configs/metrics/provenance and restore
manifest. No history rewrite or forcepush: existing historical blobs remain.
Follow devcommit -> regular mainmerge -> push origin/main only. Relation:
operator-sota-publication.


## 2026-10-29 — Complete verified-default and artifact publication preparation

Exact saved-run comparison confirms both canonical NO strategies, allowing only
run-name and runtime seed provenance. Preserve five historical presets rather
than changing their meaning.27focused tests pass; no new training/FEM needed.
Current Git tree drops from90.00 to18.74MiB by removing only generated outputs
from tracking. All275original local files and byte-verified external backups
remain; fresh-copy restoration passes. Retain scripts/configs/compact metrics,
no new binary files or history rewrite. Archive publication task and audits,
clear dashboard, then perform the authorized devcommit/regularmainmerge/mainpush;
Git branch and remote equality provide the final receipt. Relation:
operator-sota-publication COMPLETE for implementation and verification.


## 2026-10-29 — Recommend velocity-conditioned phase transport operator

For the next NO discussion, prefer fixed IC with random low-frequency spatial
streamfunction velocity structure, complementing two existing IC-conditioned
operators; random IC/joint conditioning remains a later extension. This is a
recommendation, not user approval of a numerical distribution. Retain a known
time envelope, exact divergence-free construction, current periodic FFT flux,
full-grid mass/IC constraints and mixed PDE losses. Reject amplitude-only sweeps
as the main intended demonstration and do not call prescribed CH transport a
coupled NSCH solution. Check peak deformation as well as final fields; retain
independent local/native reference separation. No implementation, training,
default change or Git authorization in this turn. Relation:
twophase-operator-design COMPLETE; archived recommendation and next steps.


## 2026-10-29 — Give random flow inputs a controlled vortex encounter meaning

User wants physical interpretation for the velocity distribution. Recommend a
counter-rotating finite-core vortex pair with circulation/core/separation/offset
randomness, motivated by vortex-drop encounter studies. Use periodic unit-mass
Gaussian cores and equal opposite circulation for Poisson compatibility; FFT
is a representation, not the physical prior. Distinguish externally maintained
prescribed stirring from freely evolving NS vortices and two-way drop dynamics.
Four-roll mill remains a physical alternative with explicit wall/device mismatch
to current periodic geometry. No numerical bounds frozen or model implemented.
Archive only lightweight schematic script/receipts plus ignored local PNG;
NumPy divergence/zero-mean checks pass. Relation:
twophase-physical-flow-design COMPLETE; no training/default/Git action.


## 2026-10-29 — Anchor two-phase scope to the supplied PINN manuscript

Direct re-read of Qiu2022attachmentp12confirms reversed vortex solves onlyCH;
p8/p9andp15-20confirm rising bubble solves NS+continuity+CH with capillary and
material coupling, four network outputs and sequential windows. Current code
implements only prescribed-flow scope. Recommend full NSCH for the user's
coupled two-phase NO objective, with random vortex conditions interpreted as
initial velocity or forcing. Equal-property2Dperiodic model is a proposed first
step, not a silent default change; future variable-density formulation and
reference choices must be explicit. Correct overly broad use of two-phase-flow
for the transport pilot. Archive page/visual verification; no implementation,
training or Git action. Relation: twophase-nsch-scope COMPLETE.


## 2026-10-29 — Design irregular-domain conditioning; defer NSCH

User defers coupled two-phase work and returns to confined CH initial-field
encoding. Fixed geometry already supplies3682triangle-centroid samples/areas.
Recommend shared point lifting into a small area-aware latent cross-attention
encoder, preserving spatial/time splitting; regular image patches plus occupancy
mask are a valid simpler control. No need to force a rectangular physical domain
or treat hole filling as phase. Volume measure belongs in aggregation/mass;
geometry/general-time convergence and local Neumann behavior require separate
validation. Existing30-window difficulty is not resolved merely by an encoder.
Archive recommendation/primary references; no implementation, default, training
or Git action. Relation: confined-ch-operator-encoding COMPLETE.


## 2026-10-29 — Start simplified geometry-conditioned CH operator

User authorizes randomizing two hole positions/radii while keeping the outer
ellipse and initial function fixed, reducing coarsening difficulty. Start an
opt-in finite random geometry-bank pilot with Gmsh physical triangle-centroid
quadrature, own visible regional operator and fixed-shape padding per domain.
Boundary point encoder supplies geometry, with shared spatial/time decoding.
Keep the same ambient IC restricted to each domain: do not multiply by moving
hole envelopes and call it fixed. A local initial Neumann mismatch is explicit.
Native reference refinement and representative local FEM checks precede claims.
No evolved labels in training, no old default/history change. Relation:
confined-ch-geometry-operator ACTIVE; NSCH deferred.


## 2026-10-29 — Test direct boundary tokens after latent geometry collapse

First5000Adam geometry pilot reaches heldoutphi3.272%/4.326% pooled/terminal,
mu8.228%/10.287%,259.34s; however swapping encoded geometry changes phierror
by almost nothing. Do not call this successful geometry dependence. Test a
simpler direct boundary-token encoder (no32-token compression), preserving
arc-measure attention, physicalbank/IC/PDE/metric/budget/sampling/optimizer.
Keep the first run and source snapshot. This is an architecture control, not
an isolated optimizer or general convergence claim. Relation:
confined-ch-geometry-operator ACTIVE.


## 2026-10-29 — Check geometry sensitivity before accepting scalar operator error

User observes nearly identical final fields and authorizes a somewhat harder
coarsening control. Direct boundary tokens improve native heldoutphi2.855/3.709%
and wrong-geometry2.855->3.425% (7/8worse), but this alone does not establish
strong conditional fidelity. Diagnose reference/model variation at identical
physical queries, with common-domain support and no cross-hole interpolation.
Keep the mild run; extend only T.2->.75 with same initial function,24geometries,
mesh/kernel/epsilon/optimizer/budget first. Off-grid neural queries must retain
the original volume-weighted mass correction, not recompute it on probe points.
Quantify mean-field versus geometry-response errors separately. Relation:
confined-ch-geometry-operator ACTIVE; harder extension authorized.

## 2026-10-29 — Prefer general heterogeneous point conditioning over distance bias

User rejects an explicit query-to-wall distance attention bias. No such patch
landed. Test a GNOT-inspired heterogeneous normalized integral-attention model:
separate boundary and domain-initial-field streams, repeated conditional reads,
shared coordinate Fourier features, and the existing separable time decoder.
Use GNOT equations3-8 with physical quadrature in the normalized sums, checked
against an explicit pairwise implementation. This is not a full GNOT reproduction:
omit query-set self-attention/MoE so arbitrary query chunks remain independent.
Do not infer that boundary-only encoding lacks sufficient information, or that
the earlier small latent control rules out Perceiver IO. Keep PDE, IC/mass,
bank, optimizer, samples and budget fixed within the longerT.75 comparison.
Report this as an architecture bundle, not an isolated cause or guaranteed gain.
Longer local FEM checks16/17 passed; native/local phase discrepancy~4.8% pooled,
~5.7% terminal remains separate. Relation: confined-ch-geometry-operator ACTIVE.

## 2026-10-29 — Retain the general point-stream control after matched cold starts

Two5000Adam/B4 longerT.75runs match all nonarchitecture configuration and20,000
actual geometry draws. GNOT-inspired heterogeneous streams reduce native heldout
phase5.293/6.220%->2.380/2.771% pooled/terminal; common-probe response error
84.42%->42.65%, amplitude43.54%->94.74% and correlation.548->.905. This supports
improved conditioning for this development cohort without explicit distance bias;
it does not isolate the cause among stream/position/depth/width changes. CPU
replays of all24fields agree with GPU saves within1.9e-15. Local FEM meanphi
improves6.886/7.907%->5.720/6.704%, so native-reference gains are not continuum
accuracy claims. Cold314/407s and warm21.46/36.29ms trade speed for accuracy.
Keep the stronger generic model as an explicit research preset, preserve the
mild pilot and windowed single-IVP defaults; no user-requested default/history
change here. Further geometry/mesh/seed generalization and kernel refinement
are separate experiments. Relation: confined-ch-geometry-operator COMPLETE.

## 2026-10-29 — Increase physical geometry response without tailored attention

User authorizes modest mesh refinement, richer fixed IC and broader random hole
distribution plus smooth plots. Add a separate h.035/eight-mode preset, same
beta1/M.02/epsilon.06/T.75 and generic model/Adam5000/B4. Both hole centers share
a broad box with independent radii. Keep clearance and rejection validation;
no hole-dependent IC or forced future shape. Frequencies are checked against
linearized local CH growth M*k^2*(beta-epsilon^2*k^2), not increased blindly.
Independent new native/local references and common-probe variation precede
training. For display, area-weight neighboring physical cells to mesh vertices
then interpolate linearly inside original triangles; mask holes. Metrics use
unmodified centroid fields. No cubic overshoot or smoothing-as-accuracy claim,
no comparison of different physical cases as an isolated method gain. Relation:
confined-ch-geometry-richer ACTIVE; old artifacts/defaults retained.

## 2026-10-29 — Test PDE-consistent geometry augmentation for the broader prior

Richer-case5000run fits16training geometries at2.016% but validates at9.184%,
so broader-prior generalization remains weak. Test axis-reflection augmentation
without changing architecture/physics/budget/base draws. Axis-aligned ellipse,
isotropic pair distances, segment visibility and physical volumes are reflection
invariant; the new broad prior boxes are invariant too. Reuse A/resolvent under
the same point indexing, reflect coordinates/boundary normals, and RECOMPUTE the
same fixed ambient IC at reflected coordinates. Do not reflect old phi0/future
solutions: IC is not assumed symmetric. Check independent matrix covariance and
initial identity before training. Draw two reflection bits per update/condition,
record actual bits, keep original8validation domains untouched and check their
exclusion from all augmented inputs. This is symmetry-based data augmentation,
not geometry-specific attention or proof that finite16coverage is the sole cause.
Relation: confined-ch-geometry-richer ACTIVE; preserve first run and references.

## 2026-10-29 — Separate training-operator precomputation from reference solves

User clarifies512precomputed random training geometries are acceptable and asks
only about constructing their operators. The earlier3.4hour extrapolation mixed
full native trajectory/refinement work into training preprocessing; it is not
an estimate of512operator-only inputs. Reflection control is not launched.
Benchmark mesh/quadrature, production visible-pair assembly, existing dense
residual metric and storage separately, with no time integration/FEM solve.
Only fixed monitoring/validation inputs need future-field references. Preserve
the existing8validation geometries when expanding training; no labels or input
overlap. Online construction is a performance choice, not mathematically
impossible. Relation: confined-ch-geometry-richer ACTIVE,512bank work authorized.

## 2026-10-29 — Measure operator-only cost before expanding the geometry bank

Three current~1160-1180node inputs, CPU/OpenBLAS1/OMP1: mesh/quadrature.518s,
production pair assembly.0588s, dense residual metric.209s, compressed storage
.537s; total1.323s/input.512serial extrapolation677s (~11.3min), not an actual
512measurement. Three independent ordered-assembly probes agree; no PDE/FEM
solve performed. Independent reference assembler costs2.35s/input separately
and is not necessary for every production-only training input. Meshing runs in
separate fenicsenv interpreter because .venv lacks meshio; initial failed
environment probe is retained in /tmp. Online construction is feasible but slow
relative to~43ms GPU updates, hence caching is pragmatic. No512future reference
generation is needed. Relation: confined-ch-geometry-richer ACTIVE.

## 2026-10-29 — Parallel operator-only bank with unchanged held-out domains

Use six spawned CPU workers (one BLAS/OMP thread each) for512training domains;
construct only mesh/quadrature, the unchanged production visible-pair operator
and existing dense biharmonic residual metric. No evolution integration or FEM
solve for new training inputs. Reuse the16existing labeled training monitors;
reserve original accepted draws16..23 as the same eight validation geometries,
reindex them512..519, and use draws0..15,24..519 for training. Reuse their exact
validated fields/local FEM files after physical/config/geometry checks. New
explicit operator-only bank format records label availability and monitor IDs;
legacy all-labeled banks/checkpoints remain loadable. Reference arrays never
enter the optimizer payload. Keep the same5000Adam/B4model/budget and compare
on the identical development validation domains; larger coverage is a hypothesis,
not a guaranteed generalization gain. Time complete preparation and training
separately; five minutes is a target, not an assumed result. Relation:
confined-ch-geometry-richer ACTIVE, user authorizes parallel generation/training.

## 2026-10-29 — Parallel preparation meets the wall-time target

Six spawned CPU workers complete the expanded512training/8validation bank in
124.703s (496newoperators,24reused labeled monitors/validation files), well below
the requested~5min target. Three new-domain actions agree with the independent
ordered assembler within1.82e-12. Reuse the exact old references/local FEM;
no training trajectories are integrated. Keep compressed cache storage (~6.11GiB)
and full padded device bank for this run; first training setup takes120.69s,
so preprocessing and cache-loading/compilation times must be reported separately.
No change to physics/architecture/optimizer or optional reflection augmentation.
Relation: confined-ch-geometry-richer ACTIVE;5000step cold comparison in progress.

## 2026-10-29 — Expanded geometry coverage improves the matched cold comparison

Same5000Adam/B4budget/model/initial parameters and identical8development validation
domains:512training inputs reduce native phase9.184/11.200% to4.690/5.454%
(pooled/terminal), while original16training-monitor phase rises2.016->4.314%.
Common4627physical probes retain exactly the same reference variation; response
error77.027->35.514%, amplitude74.423->88.478%, correlation.6453->.9362. Local2
FEM phase12.846/15.402->8.976/10.431%, so improvement is not solely native-target
cancellation. Native/local operator bias7-9% remains distinct. Actual20kdraws
visit all512inputs20..68times, never oldheldout draws16..23. CPU final24field
replay agrees<=1.64e-15 and initial parameters/reference arrays are identical.
Cold trainer431.30->524.42s reflects larger cache setup; warm43.02->43.22ms.
This supports broader coverage/reduced overfitting for one matched run, not
monotone sample-count gains, seed stability or an independent final-test claim.
Retain the512preset as opt-in research route; leave windowed single-IVP default
and prior controls/artifact paths intact. Relation: confined-ch-geometry-richer
COMPLETE; no further optimization or Git action authorized/queued.

## 2026-10-29 — Extend the512-domain operator from a matched cold initialization

User requests a longer cold run because5000step validation curves still fall.
Predeclare20000Adamsteps, changing only iteration count from the512preset; reuse
same cached512/8partition, physical/operator/model/payload and runtime seed42.
Keep the exponential LR rule .001*.95**(step/1000), floor1e-5, unchanged rather
than stretching it: the common5000step prefix remains directly comparable.
Fresh network/Adam state, canonical train.py, independent run directory. Keep
500step evaluation/1000step saves and fixed-budget final checkpoint, no held-out
selection. Compare full/terminal and localFEMphi plus geometry response and tail
trends; more steps are not assumed to guarantee convergence. Relation:
confined-ch-operator-long-training ACTIVE; no Git operation authorized.

## 2026-10-29 — Longer cold budget improves fitting but does not prove a plateau

Fixed20000step final reaches native validationphi2.463/2.837% versus5000final
4.690/5.454%, and chemical6.971% versus11.661%. Local2FEMphi8.976/10.431%->
8.111/9.473%, with unchanged independently checked native/local bias7-9%.
Initial parameters are exact and common5000metrics differ<=4.31e-16; checkpoint
parameter relative difference7.28e-15. Keep final-budget selection and expose
the complete fluctuating curve: last5000phase2.333..2.791%, fitted slope
-.0585percentagepoints/1000steps, so no claim of complete convergence or a
validation-selected best model. Cold1401.54s includes setup/compile, warm41.89ms.
Retain5000control and add opt-in20000preset, without changing the physical
horizon/model/operators or windowed single-IVP default. Relation:
confined-ch-operator-long-training ACTIVE pending replay/geometry diagnostics.

## 2026-10-29 — Complete the longer-budget control with unchanged inputs

Independent24field replay agrees<=1.45e-15; all80kactualdraws cover512domains
123..201times and the first5000updates' condition IDs match the prior run exactly.
No future arrays enter optimizer payloads; raw field/chemical/mass/sample-energy
checks pass. Same4627common queries retain exactly the same reference variation;
geometry-response error35.514->19.284%, amplitude88.478->93.316%, correlation
.9362->.9825. Archive full curves, final native/local metrics, source/config/
initial/prefix identities and compact receipts. Keep final20000model as the
explicit longer-budget result; retain the old5000control and all artifact paths,
with no numerical-core/default/Git change. Relation:
confined-ch-operator-long-training COMPLETE; no work queued.

## 2026-10-29 — Increase physical complexity with longer multiscale coarsening

User requests longer evolution and richer large/small initial ripples. Test a
separate T2.0/20explicit-wave fixed ambient IC preset, keeping epsilon.06,geometry
prior/h.035/delta.11 and generic point architecture unchanged. Keep phase bound
strictly below1; distribute energy across low/mid/high modes with weaker high
frequencies. Local linearized M*k²*(beta-epsilon²*k²) identifies likely growing
and damped bands as a guide only; higher modes may physically decay early.
Preview existing validation domains first, then recompute ALL monitoring/
validation trajectories/local checks for changed physical inputs. No reuse of
old future fields, no hole-dependent envelope, no shrinking epsilon blindly or
new tailored attention. Parallel CPU solves/precomputation precede cold20kAdam;
changed-case error comparisons are not isolated algorithmic improvements.
Relation: confined-ch-multiscale-operator ACTIVE; no Git authorization.

## 2026-10-29 — Balance modal amplitudes after the first physical preview

T2/20modepreview increases late purity to4-8% (|phi|>=.8), but initial plots
remain dominated by the previous large lobes. Compare fixed candidate ICs on
one unchanged geometry using a shared color scale; choose24more evenly weighted
modes (first8weights.20,last16weights.18, amplitude.20, strictbound.896).
Add four missing directions up to(3,+/-3), shortest wavelength.208vsmesh.035;
keep epsilon.06/delta.11 and all geometric/model assumptions unchanged. Preview
T3to permit clearer late phase separation after high-band early relaxation.
This is selection of a physical benchmark from reference fields, not network
seed/error tuning. Preserve T2/20preview/config/results as untrained candidates;
new preview uses an independent path and must precede full production bank.
Relation: confined-ch-multiscale-operator ACTIVE.

## 2026-10-29 — Parallelize independent reference domains without changing solvers

The old local checks cost~206s/domain atT.75; T3would multiply serial wall.
Add explicit optional reference_workers=6 and local_reference_workers=2 for
this new case. Each spawned CPUprocess owns one domain; native ordered-row/BDF
and local mixedP2/BE-startedBDF2/refinement thresholds are unchanged. Parent
orders records/handles manifests and rejects failures. Local worker imports
DOLFIN itself (parent stays uninitialized), meshing remains separately isolated;
all FEM workers finish before GPU. Legacy configs retain serial orchestration.
No coarsened FEM time step or relaxed tolerance is introduced. Relation:
confined-ch-multiscale-operator ACTIVE.

## 2026-10-29 — User corrects IC scope: fixed small-scale10modes only

User clarifies that the initial state is fixed and selects the previously shown
small-scale component, reduced from12to10modes. Stop the superseded24modeFEM
work and retain completed/partial outputs as historical candidates, no training.
Keep T3/epsilon.06 and other physical parameters initially; select the first10
of the old highband, omitting the two highest-|k| diagonal modes(3,+/-3), preserving
all retained amplitudes/phases (.036physical modal amplitude). No mixed bands,
new scale-control knob or parameterized IC. Preview actual evolution because
these high modes are locally damped aroundphi0, while walls/nonlinearity can seed
other scales. Do not assume late separation or change physics without evidence.
New source/training presets/paths identify10mode small-scale case explicitly.
Relation: confined-ch-multiscale-operator ACTIVE (corrected scope).

## 2026-10-30 — Retain tested FEM scheduling for the corrected10mode case

Approval quota interrupted an earlier proposed six-resolution scheduling edit;
no such change executed. On resumption, retain the working two-domain spawned
FEM checks rather than extending reference infrastructure for this experiment.
The24new10mode native references all pass in340.25s; local refinement remains
the same two geometries/three resolutions/original gates. Proceed to512operator-
only preparation and cold20kAdam only after local checks. No mixed24futurefields
are reused. Relation: confined-ch-multiscale-operator ACTIVE; no Git action.

## 2026-10-30 — User prioritizes native-only operator training over FEM

User explicitly requests training/evaluation against nonlocal references first,
deferring FEM. Stop owned FEMparent/workers, preserve partial outputs without a
passed-local claim. Permit an explicit empty operator.local_validation_indices
to mean no requested local checks for this bank; set this in the selected512
preset only. Precompute must not read/copy FEM files in that case, and evaluation
must report not_evaluated rather than NaN or a fabricated local metric. Existing
nonempty presets retain their required passed local checks. Native24refinement
gates remain mandatory. Sourcepreset retains two FEMindices for optional later
resumption. No physical/model/optimizer change; no Git operation. Relation:
confined-ch-multiscale-operator ACTIVE, native512cold20k now takes priority.

## 2026-10-30 — Matched SOAP control before changing model width

User requests SOAP and asks whether a larger architecture would help. Adam20k
still decreases nativephi55.07->51.26%inlast5k, so label slow incomplete fitting
rather than a proven stationary trap/capacity limit. First coldstart SOAP20k
with exactly the same architecture/LR/bank/physics/sampling/runtime seed, changing
only optimizer. Use existing explicit b1.9,b2.99,frequency5,maxdim128,no1D,clip10.
Preserve fixed-budget selection and compare wall/step time as well as L2. Next
capacity control may widen64->96 with heads4/depth/Fourierbandwidth unchanged;
measure memory before a full widened run. Do not tune seed or resume Adam state
for the primary cold comparison. Local FEM remains deferred and old defaults
remain until evidence. Relation: confined-ch-multiscale-operator ACTIVEextended.

## 2026-10-30 — Adam native-only result is slowly improving but inaccurate

Complete20kAdam1435.614s: native8meanphi51.260/50.784%pooled/terminal,16train
monitors50.959%, mu47.528%. Last5kphi55.072->51.260%, slope-.729pp/1000: slow
incomplete fitting, not demonstrated trapping. CPU24fieldreplay4.83e-15, nofuture
payload, sameinitialparams/80kactualdraws/all512inputs123..201visits verified.
PhysicalIC/massandsampled5timeenergychecksdo not implyfieldaccuracy. Geometry
responseerror91.711%,amplituderecovery28.423%,correlation.42165 onsame4627queries
shows weakconditionalfidelityaswell. Keepprioraccuratedefaults, archive thisas
a harder-case baseline after requestedSOAPcomparison, not a newSOTA. No local
PDEaccuracy claim orFEMfollowupqueued. Relation: confined-ch-multiscale-operator ACTIVE.

## 2026-10-30 — Temporal Fourier inputs change physical scale with the horizon

Direct code inspection confirms angles=j*pi*s with s=t/T, not2*pi*s. Four
input frequencies therefore have maximum angular frequency4*pi/T:16.755rad/s
atoldT.75 versus4.189rad/s atT3. Increasing time_features4->16 would restore the
old physical input band and add only1536trainable weights atwidth64. Nonlinear
FiLM/MLPs can produce higher frequencies, so this is an inductive-bias/optimization
hypothesis, not a strict output bandlimit or proven cause. Record as a separate
generic architecture control from width64->96. Do not change the in-flight SOAP
control, which must retain its matched4frequency input. No extra architecture
run has started. Relation: confined-ch-multiscale-operator ACTIVE.

## 2026-10-30 — Complete matched SOAP control without claiming convergence

Same architecture, initial parameters, numerical source and 80000 condition draws:
SOAP20k reduces native phase pooled/terminal51.260/50.784% to39.561/39.170%.
Cold wall1435.614->2030.369s and warm42.785->69.817ms; first matching both Adam
final metrics is SOAP8500calls/1045.747s. Last5kstillfall44.00->39.56%, supporting
slow incomplete convergence rather than a demonstrated trap/capacity limit.
All24SOAPfields replay on CPU within3.56e-15, no future-label payload or held-out
input draw. Geometry response improves but remains weak (80.07%error/41.95%
amplitude). Retain explicit SOAP research preset; do not promote this still-poor
harder case over older defaults. Width96 and time16 controls are concrete options,
not measured remedies or queued jobs. FEM remains deferred per user direction.
Archive records/source/compact receipts; generated outputs stay external. Relation:
confined-ch-smallscale10-operator COMPLETE, no active task or Git operation.

## 2026-10-30 — Optimize generic Fourier features toward the requested10% target

User authorizes wider Fourier embeddings and continued optimization to about10%
relative phase L2. First test spatial64frequency vectors(128sin/cos channels),
time32frequencies(64channels), spatial Gaussian scale2, keeping64wide backbone,
heads/depths/outputscale.1 and physical/data/loss/sampling settings. This bundles
feature count and bandwidth and cannot identify either alone. Increase SOAP
max_precond_dim128->256 so133wide lifting inputs remain preconditioned; otherwise
embedding expansion would also disable that input covariance axis. Common seed42
remains provenance, not tuned. Preserve prior20kcontrols/defaults and pure physics.
Save final optimizer state for possible explicit future continuation, changing
no numerical update. Native-only/FEMdeferral continues. Relation:
confined-ch-fourier-optimization ACTIVE; no Git authorization.

## 2026-10-30 — Diagnose growing-mode errors before global time curriculum

The Fourier64/time32/scale2 control is still learning (5.5kphase64.29%), but
slower early than priorSOAP. Frozen2kCPUdiagnostic on geometry512 finds phase
RMS decaying .0831->.0481 while native reference grows to .4476; growing-subspace
error at T is94.49%. Exact weighted graph linearization about phi=0 gives
mode growth gamma=M*lambda*(beta-epsilon^2*lambda), fastest gamma1.388 and
exp(T*gamma)64.32. This is an infinitesimal diagnostic, not a nonlinear solution
or a proof of the only bottleneck. Existing biharmonic metric weights that mode
.1857; average transformed RMS residual is .0213 early-half vs .00842 late-half.
Test the repository's existing log-time/global-horizon curriculum next, keeping
one network and the same physical T3/IC/geometry/metric. Set explicit .05time
scale, .15initial horizon and8kwarmup; same4positive times plus t0, no extra labels
or time windows. Preserve the historical operator sampler bit-for-bit when this
optional record is absent. Report this as an optimization-measure experiment,
not a physics correction or a guaranteed route to10%. Relation: active Fourier task.

## 2026-10-30 — Separate temporal Fourier width from bandwidth

Add optional static arch.time_max_frequency to the generic point operators.
Without it retain the exact arange(1,K+1) expression, RNG keys and parameter
leaves. With it use K frequencies linearly spaced from1 to the explicit maximum
in units of pi*t/T; require K>=2 and finite maximum>=1. A wide embedding need
not increase its highest frequency. This is a reusable representation control,
not an asserted cure. Keep the in-flight and queued controls at their original
implicit integer band. New bounded-band configurations will be separate cold
runs only after measuring the current curriculum. Verify old checkpoints by
independent CPU replay; no old files or defaults are rewritten. Migration README
read; no in-place checkpoint resume. Relation: active Fourier optimization.

## 2026-10-30 — Test a stable-part resolvent without weakening growing modes

Curriculum at11.5kstill74.73%, not evidence of an improvement. Prepare a separate
reference-free CH residual norm from the frozen homogeneous state m0=mean(phi0):
S=V^(1/2) A V^(-1/2), q(lambda)=M*lambda*(epsilon^2*lambda+beta*(3*m0^2-1)).
The linearized evolution is y_t+q(S)y=0. Use P=(I+T*q(S)_+)^(-1), pulled back to
physical coordinates, where the positive part is defined spectrally. All weights
are in(0,1]; growing modes(q<0)retain1, while stable stiff modes are damped.
This is an SPD residual norm with the same zero set, not a change to PDE/BC/IC
or a nonlinear reference solution. It is a frozen linearization, not claimed
optimal or guaranteed accurate. Independently verify closed-form3node spectra,
finite-difference CH Jacobian and volume symmetry/constants before any new run.
Build matrices once with explicit6CPUworkers from input-only graph/IC data; reuse
the physical bank without duplicate dense caches or labels. Keep old metric
paths/default arithmetic unchanged. Bound-band control remains separately queued;
new metric is only a candidate until validated/measured. Relation: active task.

## 2026-10-30 — Prioritize validated stable-part norm after the curriculum control

Full520domain CPUpreflight passes input-only construction, PDEbackprop/nonzero
encoder gradients and hardIC/mass, with all metric weightspositive. Curriculum
17.5k40.91% is finally competitive but far from10%. Prioritize a cold bounded
32/max4 temporal band + stable-part metric + historical uniform-sampling bundle
next if curriculumfinal stillmisses either10%target. Cancel only the owned
waiting bounded-only launcher (no trainingstarted) and retain its explicit
unrun preset. This avoids spending another fullcontrol solely on bandwidth
before testing the diagnosed growing-mode weighting. No isolated causal claim:
new run changes band/norm/sampling relative to curriculum and band/norm relative
to uniformFourier. Same243649weights/physicalbank/SOAP/budget/seed. It is not
reference supervision, geometry-specific input design or a PDE change. Relation:
active Fourier task, no Git history action.

## 2026-10-30 — Preserve state and global draws for explicit operator continuation

All completed controls still have meaningful training error, and optimizer state
is now saved. Add an explicit train.continuation.parent_run extension to the
canonical geometry trainer, for a NEW run with a higher total global iteration
budget. Require complete parent model/state/config/summary, identical numerical
configuration including architecture/sampler/optimizer/seed, and a strictly
larger total budget. Restore model AND SOAP state; global fold-in counters and
curriculum remain continuous. Replay all imported parent saved physical fields
before any new update; reject mismatch. No in-place resume, hidden state reset,
new seed or schedule retuning. Save direct-path parent provenance and separate
stage/cumulative wall times. Fresh configs retain the historical initialization,
iteration/RNG sequence and loss. Independently test real SOAP/PDE steps through
serialization against uninterrupted CPU steps, including a refresh boundary.
This adds training-budget continuity, not a claimed accuracy improvement or time
window method. Use only if the measured cold candidate remains above target and
continued convergence justifies it. Relation: active Fourier task.

## 2026-10-30 — Reuse generic logarithmic time lifting for the initial transient

Input-only initial RHS across8domains has RMS .907..987. With phi=phi0+s*raw_c,
s=t/T, the required centered raw(0)=T*F(phi0) has RMS2.72..2.96, despite phase
initialRMS~.08. Reuse the existing single-IVP logarithmic_additive convention:
s=log1p(t/tau)/log1p(T/tau) for BOTH decoder time and the IC increment, tau=.05.
Then raw_c(0)=tau*log1p(T/tau)*F(phi0), RMS.186..203 (factor14.595 smaller).
This follows exactly by differentiating the hard ansatz at0; uses no evolved
reference. A positive monotone time coordinate preserves the free solution class,
hardIC/mass and physical-time JVP/PDE. It is input/lifting conditioning, not a new
PDE residual Jacobian division. Optional phase record only; absent preserves the
historical arithmetic and old checkpoints use saved configs. Independently check
closed-form physical initial derivative, mass and off-grid query agreement.
Prepare a separate cold stable/log-time control if current20kstillmisses10%;
no outcome or isolated optimum is assumed. No model growth or geometry-specific
prior. Relation: active Fourier task.

## 2026-10-30 — Prepare a unit-output-gain control before further model growth

The existing point decoder uses output_scale=.1. Initial derivative scaling shows
centered correction magnitudes can be much larger than the initialized decoder.
Prepare an explicit unit_output variant of the log-time preset changing ONLY
that existing static gain to1.0, the phase field's natural unit scale. No bound,
new parameters, different loss/labels or geometry feature is introduced. This
is not yet a measured/queued run, and the current log-time20k must finish first.
Check initial physical ranges and finiteness from input-only data before any
trial. Prefer this inexpensive parameterization check to speculative geometry-
specific conditioning or an immediate large-model change; if used, report the
controlled gain change and actual metrics, not an assumed improvement. Relation:
active Fourier task.

## 2026-10-30 — Prefer the simpler time coordinate for the gain-only control

Log-time17.5k23.43% is comparable to linear-time23.2%; no clear global benefit.
User values general/simple schemes. After the complete20k comparison, select
log only if BOTH primary phase metrics improve over linear by at least one
absolute percentage point; otherwise use the historical linear coordinate.
This is a practical development-selection threshold, not statistical significance.
The fifth cold control will change ONLY output_scale .1->1 relative to that
explicit selected baseline. Preserve both explicit variants; cancel/recreate only
the idle unit-log waiting launcher, not the active20kcontrol. Reference fields
still never enter optimizer loss/payload. Same512/8development cohort, no fresh
test claim. Relation: active Fourier task.

## 2026-10-30 — Independently check a linear causal defect preconditioner

The unit-gain control at12k26.29% remains comparable to priorparameterizations.
Investigate loss conditioning in time before claiming a representationfloor.
For frozen modal q, solve z_t+q*z=r with z(0)=0 on piecewise-linear nodal r.
Exact interval coefficients are a=h[1-(1+d)exp(-d)]/d^2,
b=h[d-1+exp(-d)]/d^2,d=q*h; use checked Taylor limits around0. Retain an
additional first output(h1/2)*r0 so the discrete map is injective, while the
propagated initial response remains0. This is one global linear residual map,
not time-window training or a nonlinear reference solver/output prior.
Independent SciPy quadrature differs<=1.64e-16; scalar constant/linearforcing
checks and positive singularvalues pass. Frozengeometry512 stable20k has
physical errorRMS.03946, spatialdefectRMS.03192, causaldefectRMS.08357;
terminalerror.07589 vs causaldefect.24019. These are diagnostic scales, not an
assertion that linearized defect equals nonlinear error. Prototype only, no
productionintegration/queuedtraining yet. Compare another frozenmodel and
validate fixed-time quadrature/AD/physicalgradients before deciding. Relation:
active Fourier task.

## 2026-10-30 — Measure minibatch noise before adding model/loss complexity

Frozen final-output-weight gradients on16traininginputs/8time draws show, at
Nt4, geometryvariance .0004976 and shared-timevariance .00008021. Estimated
B4totalvariance .0002046. Nt32 reduces shared-timevariance to3.187e-7 and B4total
to.00008697; B16/Nt32 estimate.00002198 (9.3x lower). This partial-gradient
finite-cohort probe is not a full-network proof, but motivates a simpler batch/
time-count control before integrating the causal prototype or growing the model.
Keep the SAME expected objective by explicitly preserving the legacy Nt4+0
initial-PDE fraction1/5: L=.2*l(0)+.8*mean_positive(l(t)). For stratified uniform
positive times, its expectation is independent of Nt. This is not an IC loss.
Add optional initial_residual_fraction; absent retains exact old mean arithmetic.
Measure Nt16 separately, then consider B16/Nt16 with a fixed10k cold budget.
No training has used these new counts yet; no change to PDE, input priors, seed
strategy or geometry/query architecture. Relation: active Fourier task.

## 2026-10-30 — Cold-test B16/Nt16 with preserved PDE expectation

The separate Nt16 frozen-output-gradient measurement gives geometryvariance
.00036054,timevariance1.973e-6. Estimated B16/Nt16 variance2.451e-5 versus
B4/Nt4 .0002046 (8.35x reduction). This is a measured partial-gradient estimate,
not a promised full-network L2 gain. Cold-test B16/Nt16 for10000updates, keeping
same64wide243649parameter model, linear-time/unitgain/stablemetric/seed/LR.
Explicit initial_residual_fraction=.2 preserves the legacyexpected objective.
New weighting value/fullparametergradient agrees with old Nt4mean, and toy
B16/Nt16backprop plus invalidfractions pass (2tests32.76s). Record first-update
allocator stats to assess actual full physics/backward/SOAP memory. No fixed
nodes, new PDE, future-field labels or geometry-specific features. Causal defect
prototype remains unintegrated; its scalar tests/diagnosis do not assert a
nonlinear error equality. Consider strictcontinuation only after this fixed
pilot finishes and actual errors are known. Relation: active Fourier task.

## 2026-10-30 — Prefer state-preserving budget extension while larger batches improve

At6.5k, B16/Nt16 phase21.59/23.15% improves on prior20k22.73/24.30%; both
training and development errors are still falling. Frozen stable20k modal
diagnosis places mean90.94% pooled/90.63% terminal error energy in the growing
subspace of the homogeneous-initial-mean CH Jacobian. This is a linearized
diagnostic, not a nonlinear-mode classification theorem or an error estimator.
It does not support simply raising the highest Fourier frequencies. Finish
fixed10k; if either primary target still exceeds.1 and BOTH primary errors
drop by at least.01 over its last5k, continue the complete state to20k TOTAL.
This is a practical development-budget rule, not a significance test or
minimum-error checkpoint selection. Use explicit batch_continue config/new run;
retain model/SOAP state, scheduler/global draw counters and physical objective.
No wider model, new seed, LR reset or changed residual is bundled with this
extension. If the rule fails, stop that extension and diagnose before another
architecture/loss experiment. Relation: active Fourier optimization task.

## 2026-10-30 — Prepare a width-only control without raising Fourier frequencies

B16/Nt16 at14.5k continues to improve (16.86/18.14% phase, train12.61%).
Frozen10k PDEloss/field-error association remains positive; no proof of a
capacityfloor or ineffective objective. Input-only width64/96/128 CPUpreflight
has243649/522145/905089trainableweights and finite SOAP states. Prepare an
explicit batch_wide preset changing ONLY backbonewidth64->96 from the10kB16
cold preset. Keep128spatial/64temporal Fourier channels, frequencyband/scales,
fourheads/depths, SOAP/B16/Nt16/LR/physical inputs and expectedobjective.
The preparation is not a trained accuracy/memory claim and is not queued;
finish current20k first. This reserves a conventional capacity test instead of
geometry-specific input features, another residual design or speculative
highest-frequency growth. Relation: active Fourier optimization task.

## 2026-10-30 — Permit an explicit state-preserving learning-rate reduction control

At16.5k the unchanged B16 trajectory is16.29/17.53%, still improving more slowly.
Prepare a conventional short learning-rate fine-tuning alternative before paying
for a wider cold restart. Default continuation stays strict. An explicit positive
factor<1 may allow ONLY lr_init and lr_min to scale by that declared factor;
require both values to match, reject unknown options and every other numerical
change. Import complete model/SOAP state and original schedule count, so this
scales the ongoing schedule rather than restarting it. Installed SOAP0.2.2
source applies learning rate after its adaptive transformation; independently
test equal-gradient update ratios and equal adaptive states through serialization.
Candidate factor.3/5000newupdates is a prepared control, not a measured benefit
or queued job. Physics, loss, model, RNG and input sampling stay fixed. The active
20k control finishes first; no runtime mutation. Relation: active Fourier task.

## 2026-10-30 — Select the short learning-rate control after the complete20k run

Unchanged-schedule B16/Nt16 finishes20k with phase15.330/16.469%, train10.636%,
mu28.500%; cumulative5609.284s. Target remains unmet. First try the prepared
.3 schedule scaling for5000newupdates (25kTOTAL), preserving all states/global
draw counters and input/objective/model. Actual initial fine-stage LR is about
1.075e-4 because the inherited counter remains20000. This lower-cost ordinary
optimization test precedes a96wide cold restart, not a promised improvement.
Use a new run/fixedfinal25k and report it even if worse; no min-validation or
seed selection. Three focused continuation checks pass across the combined run
and corrected scalar-ratio test; the existing Optax scalar-schedulefloat32
roundoff is accounted for without changing factory arithmetic. Relation: active
Fourier task; wider candidate remains prepared, unrun and unqueued.

## 2026-10-30 — Conditional width96 cold control if fine-tuning still misses the target

Fine-control first1000updates are15.105/16.244%, only a small improvement over
20k15.330/16.469%; complete its fixed5000newupdates. If either primary phase
metric still exceeds.1 at25kFINAL, cold-test prepared width96 for10000updates.
Only backbonewidth changes from the B16/Nt16 cold preset: same fixed Fourier
directions/bandwidth, sampling counts/expectedobjective, SOAP/LR, physical bank,
global interval and common runtime seed. No hand-coded geometry feature or new
residual accompanies the capacity test. Input-only initializer/finite SOAP state
preflights passed; actual fullGPUmemory/time and accuracy remain to be measured.
Run sequentially after the owned fine process exits, record conditional selection
and every outcome. Do not select a minimum-error checkpoint or silently fall back
on different batch/dtype after a failure. Relation: active Fourier task.

## 2026-10-30 — Diagnose a real geometry-generalization gap and prepare known-RHS conditioning

Frozen25k model: production PDEobjective on all512training inputs averages
9.43384e-5, versus.00118502 on8unseen inputs (12.56x). Seven unseen cases exceed
the training maximum; the eighth is at99.80percentile. 32/64time-quadrature
checks differ<=.6142%; original16and new496training cohorts have similarmean
9.030/9.447e-5. Input physical specifications/operators remain checked; no
unique cause is proved, but remaining error is not solely a step-budget issue.
Keep the independent width96 run unchanged. Prepare an OPTIONAL known-input
encoder control: [x,y,phi0,T*F_g(phi0)], where
F_g(phi0)=-M*A_g[beta*(phi0^3-phi0)+epsilon^2*A_g*phi0]. This is one evaluation
of the prescribed PDE on prescribed initial data, not a trajectory label,
future-field prior or hard initial-derivative constraint. It supplies discrete
operator response beyond coordinates/initialvalues; the principle applies to
first-order autonomous evolution systems. No loss/PDE/horizon change. Default
off; require explicit heterogeneous domainchannel count4 and independent formula,
mass, loader/no-label and legacy replay checks before any experiment. Reject
unsupported augmentation combinations rather than using stale known features.
Relation: active Fourier/geometry-operator optimization task.

## 2026-10-30 — Use idle CPU for a separately labeled known-RHS pilot

Known-input feature checks pass: independent CH/BDF derivative, volume-mean-zero,
hardIC/mass, offgrid/mask and gradient checks, plus original16operatorregressions.
Real geometry512 initialization is finite, exactIC/mass6.97e-18; knownT*F0RMS
2.8727/max10.3611,243713weights (only64more thanbase). Keep the GPU width96
cold control unchanged. Run an explicit1000step CPU-only pilot with samephysical
scheme/B16/Nt16/SOAP/commonseed,100stepmonitoring/500stepcheckpoints,8CPUaffinity
and1BLASthread. No FEniCS/MPI work. Cgroup memorylimit96.6GB/current32.2GB leaves
headroom. This is a preliminary backend-distinct diagnostic, not a matched GPU
accuracy ranking or SOTA promotion. No optimizer/numerical fallback if slow or
failed; preserve/log its actual outcome. Canonical train.py remains the entry.

## 2026-10-30 — Stop the CPU screening pilot after measuring inadequate throughput

CPU first100updates take~5.3s each, projecting over1h for the intended1000step
screening (memory remains within96.6GBlimit). Lastreported100step phase66.05/
65.80% is unconverged and not an accuracy ranking. Stop only the owned CPU
PID100148 and its waiting postprocessPID100505, retain rawlogs/config/initial
checkpoint/termination record. No complete1000step checkpoint or summary is
fabricated, no numerical failure or feature-effect conclusion is inferred.
GPU width96PID91175 continues. Evaluate the optional known-initial-RHS input
with a separate matched GPUcold control if target remains unmet; do not reuse
this incomplete CPU probe as SOTA or a backend performance comparison. Relation:
active Fourier task, prior CPU-screening decision.

## 2026-10-30 — Conditional matched-GPU initial-RHS encoder control

If either primaryphase L2 still exceeds.1 after fixed width96cold10k, run the
prepared initial_rhs10000step GPUcold preset. Relative to the B16/Nt16 cold
baseline, only the known initial tangent input and required domaininputdim3->4
change;64body/243713weights, sameFourier/bandwidth/SOAP/LR/physics/loss/sampling/
seedpolicy. Keep querycoordinates and free output/hardIC/mass unchanged. Do not
transfer partialCPUweights or rank the abortedCPUprobe. Use new run and final
10kcheckpoint; retain all outcomes. Input derivation, masking, physicalderivative,
labelseparation and original16regressions pass; realinputinitfinite. The optional
feature remains defaultoff until actual GPU/native/61time/replay evidence supports
selection. This is a test of a general known-PDE response representation, not a
new physical hypothesis or reference-shape prior. Relation: active Fourier task.

## 2026-10-30 — Prepare an incremental1024input-bank control for geometry coverage

The all512/unseen residual gap12.56x motivates a conventional data-coverage
control, not another physical formulation. Extend purephysics inputs512->1024,
preserving the exact original16monitors/8validation references and physical
prior/IC/PDE. Reuse all520existing records by accepted draw identity, including
operator-only inputs; build only512new operator/quadrature records, zero new
trajectory/FEM solves. An explicit hardlink reuse mode avoids duplicating the
~6GiB old payload on the~12GBfree filesystem. Existing defaultcopy behavior and
native-source preparation remain valid. Require identical physical specs,
unmodified original held-out draws, safe source paths and correct label roles;
no silent I/O fallback if hardlinks fail. Source inspection confirms isolated
Gmsh/meshio-only meshing and CPUJAX operators, no DOLFIN/FEniCSMPI solve; keep
GPU training independent. Verify logical remapping/reference availability and
inode identity in focused tests before generation. New training/bank-growth
accuracy is not claimed or queued yet. Relation: active Fourier task.

## 2026-10-30 — Continue the verified wider model with full state to20k

Width96 cold10k passes native/61time/CPUreplay/no-label gates:15.3286/16.4277%
vs width64 matched10k18.9452/20.2599%, at428.82 vs219.25ms warmupdates.
Keep all otherphysical/model/sampling/optimizeroptions unchanged and continue
its exact finalmodel+SOAPstate/globaldrawcounter for10000newupdates (20kTOTAL).
Use the established strict continuation path and new run; no state reset/LR
change/window/newconditionfeature. Serialize after owned initial-RHS GPU10k
completes. This tests further optimization of the promising general capacity
control, not a guaranteed10%result. No checkpoint/min-validationselection.
Incremental1024inputbank preparation remains separate and changes no current
trainingdata. Relation: active Fourier optimization task.

## 2026-10-30 — Queue a matched1024coverage control after the wide continuation

User asks whether training/unseen field errors justify enlarging the bank.
Best25k has nativephase9.3178/9.8983% on16training monitors vs14.3782/15.4513%
on8unseen geometries (pooled/terminal), ratios1.543/1.561. This supports a
coverage control but does not prove the sole cause; most training inputs have
no fieldreferences. Frozen512physics gap12.56x is a squared-lossratio, notL2.
Incremental1024bank nowPASS:129.565s,520unchanged hardlinked oldrecords/5816
exactarrays,512newknowninputs, original8devdraws16..23 preserved, zeroPDE/FEM
solves. Nmax1353/Kmax97, estimatedpaddedpayload16.804GB (~doubleduplication
33.6GB under38.184GBGPUlimit; actualfirstupdate muststillbechecked).
Queue canonical1024cold10k after owned width96continuation20k exits. It changes
only inputbank size/sourceprovenance relative64B16/Nt16cold10k; sameIC/PDE/T3/
architecture/loss/optimizer/seedpolicy. NoRHSfeature, warmstart ornewlabels.
Retain fixedfinal result even if worse. Alloldreferences/dense61arrays are
identical and only indices512..519->1024..1031 remap; explicit bank-growth audit
is required, never compare arbitrarydifferent references. NoGPUconcurrency,
noautomaticbatch/dtypefallback. Relation: active optimization and latestquestion.

## 2026-10-30 — Capacity improves near10%; larger bank alone does not at fixed10k

Both queued runs completed and fullnative/61time/CPU24field/no-label/physical
gates PASS. Width96/512inputs/20k:phase11.3836/12.2805%,61time10.92995%,
training16monitor8.0986/8.6376%; cumulative9972.284s,CPUgap4.219e-15. It beats
matched64/512/20k15.3301/16.4691% and prior64/25k14.3782/15.4513%.
1024inputs/64width/10k:20.2116/21.7872%,61time19.3169%,49.14min;
matched512/64/10k18.9452/20.2599%. Trainingmonitor15.3082->18.2987% also worsens.
The smaller train/unseen gap alone does not establish bettergeneralization;
optimization/capacity and finite per-input exposure remain confounded with
coverage (same160kdraws overtwiceas many inputs). No larger-bank SOTApromotion.
Actual1024GPUpeak32.441GB<38.184limit,live18.051GB; nofallback/failedrun.

Width96 last17500->20000 nativephase12.124->11.384% fallssteadily. Continue its
exact complete model/SOAPstate/counters and unchanged scheduledLR to30kTOTAL
(10000newupdates), rather than adding features or changing physics/loss. This is
the existing general budget-extension mechanism, fixedfinal/no seed/checkpoint
selection. No1024followupqueued now. Preserve both negativecoverage and positive
capacity controls in docs/index; current10%target remainsunmet andone-seed/
8reuseddevelopment limitations remain. Relation: active optimization/lateststatus.

## 2026-10-30 — Recover an incomplete30k run without discarding SOAP history

On explicit userresume, PID132521/watch132891 are gone, GPUidle, no30ksummary/
finalmodel/finaloptimizer; rawlogends26500 withphase10.2406/11.1150%. NoPython
traceback or cgroupOOM/oom_kill. Exitcause isunconfirmed; previousapprovalreview
quotaerrordoesnotprove it killedtraining. Latestmodelcheckpoint26000 lacksits
SOAPstate, so it cannot be advertised as an exact-state continuation. Keepthat
run/log/checkpoints incomplete. Restart samefixed30k recipe from independently
validated20kfullstate in aNEWrun, no optimizerreset or physicalchange. Ordinary
GPUpolicy may produce rerunvariation; don'tclaim byteidenticalfutureupdates.

Add intermediate optimizer snapshots and a step/model/state marker alongside
existing every1000step modelcheckpoints. Publish markeronlyafterbothpayloads
areclosed/atomicallyrenamed; no new loss/update/configchange. Verify realSOAP
recovery acrosscheckpoint with focusedtinytrainer beforelaunch. Explicitly
launch ownedtraining/postprocess in detachedOSsessions withdirectlogpaths/PIDs
so normaltoolsessioncompletion doesnotterminateauthorizedlongrunningwork.
No broadprocesskill/FEM/Gitaction. Recordlastincomplete outcome, notminselected
checkpointpromotion; fullfixedfinal/native61/CPUreplay gatesstillrequired.
Relation: activeoptimization, usercontinue, interrupted30kstage.

## 2026-10-30 — Finish fixed30k and prepare a portable selected-recipe entry

Detachedretry successfully completes30k: phase9.66090/10.51306% (pooled/terminal),
trainingmonitors5.92428/6.30245%, native saved-field checksPASS; dense61/CPUaudit
stillrunning at thisdecision. This meets the requested roughly10% pooledphase
aim, not a claim that terminal/allgeometries/allphysicalfields are below10%.
Prepare train_operator_smallscale10_best.py as a cold entry with SAME numerical
settings, removing only parent-run dependency. Exact configdictionary comparison
against actualsaved30krecipe passes after removing runtime seed/runname and
continuationprovenance. Do not change canonical time-window defaults or old
controlpresets. Report measured error/time as the staged10k+10k+10k result;
a separate cold30000run/seedstability has NOT been measured. Finalbestpromotion/
taskclosure waits fullnative61/CPUreplay/physicalgates. Relation: active task,
usercontinuecompletion, no architecture/PDE/optimizerupdate change.

## 2026-10-30 — Close the approximately10% pooledphase optimization after full validation

Fixed30kfinal is9.66090% pooledphase/10.51306%terminal, dense61time9.18872%;
requestedapproximately10% overallphase aim is reached. Terminal/allgeometries/
mu are not allbelow10% (worstgeometry17.255%,meanmu21.056%). Independentnative
metrics/61time massenergy/CPU24fieldreplay4.334e-15 andfullstate/draw/no-label
checksPASS; no FEM/freshfinaltest/multi-seed claim. Promote this fixedfinal as
currentbest, retain1024negativecontrol andoriginalincompleteattempt. Selected
coldconfig matchesnumericalsettings; measurednumberscome fromstaged10k+10k+10k,
not aseparatecold30k. Canonicalwindowdefaults/oldpresets unaffected.

Archive task underdocs/tasks/archive/confined-ch-fourier-optimization.md; update
README/index/PROGRESS toactualcomplete/noactivejobs. Allrunner/training/CPUmonitor
processes exited. Furthergeometrycoverage/seed/FEM studies are optionalfuture
work, not a reason to keep this boundedpilot active. NoGitcommit/push/tag/history
change authorized orperformed. Relation: completedFourieroptimization task.

## 2026-10-30 — Blind random gallery of the completed CH geometry operator

For the requested additional physical fields, draw five of eight reserved
development geometries uniformly without replacement and persist IDs before
reading errors. Use the selected fixed30k final checkpoint's saved, already
CPU-replayed fields; do not select favorable examples or retrain. References
remain native graph/BDF, not FEM. Use common phase/error scales and original
mesh interpolation only for display. Interpolate raw absolute errors through
the positive reconstruction, rather than taking absolute value after signed
interpolation (which can cancel errors). Relative L2 stays on original physical
cell values with area weights. Relation: confined-ch-random-gallery task.

## 2026-10-30 — Recommend separated capacity/refinement pilots before new hardware

User asks whether more points/network capacity and another GPU are needed.
Measured matched20k width64->96 phase15.33->11.38% supports recommending a
width128control at unchanged physical scheme and h=.035. It does not prove a
capacity floor or future gain; width128GPU training remains unmeasured. Recommend
a separate h=.030 native spatial-refinement check on1-2same geometries before
building a full refined bank; keep epsilon/delta fixed and use common queries.
Current9.66% is error against the same native discretization, so it alone does
not implicate point density. Refining h at fixed delta does not remove local
finite-horizon bias. Avoid simultaneous capacity/mesh changes as a first control.

Verified system48GiB; selectedrun peak active15.72GiB versus allocator35.56GiB.
No current need to request another GPU for modest pilots; full-run feasibility
requires an actual short GPU probe. Dense residual metrics for all520padded
geometries use7.07GiB now; h^-2 point scaling estimates13.10GiB at h=.030,
before activations/workspace. Network parameters grow522145->905089. Disk only
4.6GiB free, so a separate full refined bank needs storage preparation. This is
an assessment, not a launch/default/solver/migration/Git change. Relation:
confined-ch-density-capacity assessment.

## 2026-10-30 — Reclaim package caches without deleting numerical evidence

User explicitly authorizes conservative removal of genuinely unused/redundant
files. Inventory finds about11GiB uvcache,2.3GiB npm content cache,0.5GiB pip HTTP
cache, while the protected experiment data/logs occupy about73GiB. Reclaim
package downloads through supported cache commands, preserving installed
environments and all numerical artifacts. Scan of three project .venvs,
miniconda3 and managed uv installs finds no symbolic-link targets in candidate
cache roots. Honor uv's in-use checks; do not force cache-lock removal or edit
uv internal files manually. Record actual filesystem recovery rather than
equating logical cache sizes with reclaimed physical blocks.

Do not delete Trash (contains historical experiment outputs), OpenCode history,
IDE runtimes, migration backup, checkpoints, references or tf-logs. Conda
tarball/index/log dry-run reports zero recoverable bytes; do not clean extracted
package stores or installed environments. No new training, relocation or Git
operation. Relation: active disk-cleanup task. Official cache semantics checked
at https://docs.astral.sh/uv/concepts/cache/.

## 2026-10-30 — Remove nine verified orphan MPI shared-memory pools

After package-cache cleanup, inspect exact nine128MiB shared_mem_cuda_pool files
under /tmp/ompi.autodl-pro-7775bcfa7d82.0/jf.0. Each is a regular file older than
3600hours. Complete readable /proc maps/fd/cwd/root audit finds no references
and no process with libmpi loaded; no denied process inspection. Record exact
paths/inodes/sizes/times before deletion, recheck identity and process usage at
deletion. Remove only those nine stale pool files (about1.125GiB), retaining
session directories and all other files. Do not run ompi-clean or terminate
processes. Relation: disk-cleanup; user-authorized unused temporary-file cleanup.

## 2026-10-30 — Complete conservative cleanup and retain unique numerical outputs

Normal uv/pip/npm cache commands and nine individually verified orphan MPI
pool deletions recover measured9.805GiB: free4.529->14.334GiB. Package-manager
logical size reports exceed physical recovery because installed hardlinks keep
shared blocks.26protected artifact metadata checks, reference514/518readability,
project CPU JAX/autodiff and separate dolfin2019.1.0 import PASS. Retain numerical
data/tf-logs, checkpoints, environments, migration backups, Trash with old
experiments, app histories and IDE runtimes; no more deletions are necessary
for immediate modest pilots. Full new refined512bank estimated10-12GiB would
leave tight headroom, so optional30-50GiB extra capacity is preferable to losing
unique experiment evidence. No data migration/training/Git action. Archive task
and return dashboard to idle; exact receipt docs/tasks/disk-cleanup-receipt.json.

## 2026-10-30 — Execute separated width128 and small spatial-refinement controls

User explicitly approves proceeding. Add an opt-in width128cold30k preset which
differs from selected cold recipe only in backbone width; preserve512inputs,
B16/Nt16, Fourier arrays/depth, physical scheme, FP64ordinarySOAP and schedule.
Run a full-bank production-loss/optimizer GPU probe before launching canonical
train.py for fixed30k. Retain fixedfinal/paired checkpoints and durable detached
runner; no default promotion or old artifact deletion. Same runtime seed is
provenance rather than a tuned strategy option.

Before GPU work, independently assemble/refine native h=.030 references for
existing development geometries514/518 (previously observed worst/low-error
diagnostic cases, not a new random/generalization test). Preserve holes, IC,
epsilon=.06, delta=.11 and time refinement. Compare on common uniform physical
queries with both visible-centroid P1 and original-triangle P0 reconstruction;
report IC reconstruction errors/support explicitly. Do not subtract IC errors,
hide boundary support exclusions or identify reconstruction differences as pure
operator error. No full512refinedbank or localFEM yet; tasks are separated to
attribute capacity and mesh effects. Relation: confined-ch-width128-refinement.

## 2026-10-30 — Width128 GPU probe passes; start fixed30k with existing hardware

Two native h=.030 geometry514/518 references pass time/mass/energy gates before
GPU work. P1commonquery differences1.728/1.338%, P0differences11.569/11.273%;
initial reconstruction/supported-area differences show these are not pure
operator-error bounds. Preserve both metrics; no fullrefinedbank now.

Fullbank width128/12production SOAP updates pass exact Fourier/geometry/time
stream identity and finite-gradient/no-label checks. Activepeak17.354GiB versus
35.56GiB allocator; warm10updates .575272s, firstcompile359.232s. Current48GiB
card is sufficient for this unchanged-mesh control. Discard probe updates and
start fresh canonical fixed30k under detached runner; no batch/precision/seed/
policy change or default promotion. Estimated5-6hours includes validation, not
measured completion. Setup attempt01's missingmeshio error is preserved; use
existing explicitFEniCS mesher in attempt02 before GPU, no environment install
or training-seed retry. Task remainsactive until full outcome and audits.

## 2026-10-30 — User requests a cold beta2=.9 SOAP control

User explicitly proposes beta2=.9 and asks to rerun directly. Extend the current
width128 task with a new opt-in preset differing only in train.soap_b2 .99->.9.
Inherited shampoo_beta=-1 follows b2, so both rotated Adam variance and Gram
EMA change; describe this as coupled beta2/Gram-memory control, not an isolated
Gram-only test. Keep architecture, LR, batch/time streams, FP64/ordinary policy,
data, seed provenance and fixed30k budget. Do not resume the deferred optimizer
implementation/repeatability branch or change unrelated SOAP settings.

At a confirmed closed paired checkpoint, intentionally stop the owned .99
runner/trainer and preserve its incomplete run, model/state pairs and online
metrics. This follows the user's request to restart; no concurrent GPU jobs or
unrequested wait for the original30k. Record exact stop point, verified process
identities, previous journal and deliberate reason; don't label the partial
run a completed30k or change its saved config. Start .9 from the same fresh
initialization and RNG counters in a new directory. Audit initial parameters,
actual draw prefixes and same-step L2, then compare fixed30k to old96widthbest.
Currentbest/defaults unchanged pending completed validation. Relation: active
confined-ch-width128-refinement task, current user steering.

## 2026-10-30 — Audit encoder capacity and hardware before another scale increase

User asks whether more network capacity or a more efficient encoder is needed
and offers RTX5090. Extend the active width128/beta2 task with a CPU-only
architecture/shape and traced dot-work audit while its authorized GPU run
continues. Do not interrupt it, launch competing GPU work or change its saved
architecture/optimizer. Separate computational reuse from representation:
geometry/spatial conditioning is shared over time and normalized attention uses
associative feature moments, but per-head feature size is finite. Existing
geometry-swap/response checks establish input dependence, not sufficient
capacity. Parameter growth alone cannot establish a convergence benefit.

Inspect widths128/192/256, component parameter counts and shape-dependent SOAP
preconditioner coverage. Keep FLOP estimates explicitly distinct from measured
GPU timings; no component bottleneck ranking from analytical counts alone.
Check official RTX5090 memory/FP64 specifications before a migration
recommendation. No new mesh library, reference labels, precision change,
full-training/default promotion or GPU transfer is authorized by this audit.
Relation: confined-ch-width128-refinement, encoder/capacity/hardware follow-up.

## 2026-10-30 — Preserve FP64 feasibility result within its measured scope

User recalls the earlier good FP64 benchmark and asks whether48GiB indicates a
modified3090. Re-read the archived actual timings and dtype/IR checks rather
than discard them based on vendor peaks: corrosion203.262/226.737ms FP32/FP64
is valid for that legacy deterministic workload. Later serial graph-lowering
evidence prevents generalizing its11.5%slowdown to current NO or a hardware
FP32:FP64 ratio. Pure FP64 GEMM .636TFLOP/s is compatible with a normally boosted
3090; FP32 kernel throughput there was well below its nominal peak.

Use metadata-only CUDA Driver API during training, with no context/allocation/
kernels. It reports82SM,CC8.6, single:double precision performance ratio64.
NVML48GiB is nonstandard versus official3090 24GB, so expansion/platform
customization is a plausible inference, not a confirmed physical inspection.
Do not claim enhanced FP64 units, identify board modifications or infer a
measured5090 ranking. Preserve old benchmarks; record direct device receipt,
source definitions and uncertainty. Relation: active width128/capacity task.

## 2026-10-30 — User requests FP32 on the existing GPU

User explicitly asks to try FP32 because current NO training is slow, and
clarifies to keep the current GPU. Extend the active task with an explicit
width128/beta09 FP32 preset and complete compute-dtype plumbing. Preserve
FP64 reference/operator/metric construction and validation on the host; round
the finalized model and floating training inputs once to FP32. Keep JAX x64
enabled for unchanged initialization/time-RNG/reference construction, not for
network/PDE/SOAP arithmetic. Generate the same FP64 time draws and cast them;
do not silently change random streams, architecture, batch, physics or SOAP.

First run focused CPU precision/backward-compatibility checks. At a verified
closed model/optimizer pair, intentionally stop the owned FP64 runner/trainer
and preserve their partial status/checkpoints and journal. Run a production-size
FP32 finite/dtype/time/memory probe, then a fresh canonical30k run only if it
passes. No GPU replacement, mixed-precision fallback, continuation across
dtypes or default promotion. Save matched-step/elapsed comparisons and validate
against the original unrounded native reference. Precision-aware independent
IC/chemical checks must use declared rounding bounds, never obsolete FP64-only
thresholds or blanket relaxation. Relation: confined-ch-width128-refinement.

## 2026-10-31 — Keep FP32 SOAP updates from transient promotion

Production-size preflight catches a pinned SOAP detail with globalx64 enabled:
Python beta powers produce a FP64 bias-correction scalar, multiply every FP32
update in FP64, then cast back. Model/state dtype checks alone miss this.
Keep the shared optimizer and upstream SOAP implementation unchanged. The local
operator precision adapter supplies FP32 beta1/beta2 scalars only for FP32SOAP;
FP64/Adam paths delegate unchanged. Nominal hyperparameters remain the same.
CPU7update/refresh and lowered-IR checks now pass with no nonscalarFP64 tensors.
Scalar configuration literals that are cast toFP32 are permitted and counted;
they are not a mixed-precision network/matrix/QR fallback. Retain failed probes:
01config tuple/list mismatch,02IR promotion, both before optimizer updates.
Attempt03 uses the same numerical config and seed, with this precision fix;
no training-seed selection, changed algorithm or new hardware.

## 2026-10-31 — User authorizes moderate FP32 operator capacity increase

Continue the active capacity task with a fresh width192/four-head control:
head dimension32->48, spatial Fourier directions64->96 (128->192sin/cos
channels), unchanged four cross-attention blocks and three FiLM decoder layers.
Keep the fixed512/8geometry bank, PDE/constraints/metric, FP32/ordinary policy,
SOAP beta2=.9, LR, B16/Nt16, sampler keys and fixed30k final budget. No learned
weights or optimizer state imported. Reject changing geometry density, deeper
networks or jumping directly to256 while testing this moderate enlargement.
This jointly enlarges backbone and Fourier feature count, not a width-only
ablation. Independent initialization follows the same global seed policy;
different-shaped weights/features cannot be called identical initial arrays.

Set explicit SOAP max_precond_dim512 to retain both FFN axes at width384;
leaving256 would silently remove eight preconditioned axes. For the128baseline,
256 and512 have identical coverage because no learned axis lies between them;
the temporal output axis768 remains excluded under both. Record this coupled
setting and verify shape/state coverage, instead of attributing any measured
gain solely to head dimension or promising a precision improvement.

First finish/check the prior30k FP32 audit, then use exclusive production-size
25update GPU/IR/finite/memory and independent CPU replay gates. Discard the probe
and cold-start canonical train.py only on success; automatically assess native,
dense61, geometry response and CPU/input-draw audits. Preserve all old results,
do not promote defaults or select a best seed/checkpoint. Relation: current
confined-ch-width128-refinement task, explicit user approval of proposed192width.

## 2026-10-31 — Close the moderate capacity control at its prescribed final budget

Completed width192/fourheads/Fourier192feature cold30k improves native mean phase
9.7841->8.9148% and terminal10.5799->9.8017% against completed width128FP32;
61time phase9.3192->8.3458%, coldtraining wall+22.52%. Actual30000geometry batches
are identical, full CPU/state/input/physical audits pass. This supports moderate
joint capacity growth within this benchmark; it cannot isolate head dimension
or establish a multi-seed/continuum result. Two of eight dense geometries worsen.
Retain fixed30k final despite a lower29500validation point, reject automatic
best-heldout checkpoint selection, immediate256/longer training or default
promotion. No further run is queued. Preserve previous selected defaults and all
partial/control artifacts; archive the completed task with direct result paths.
Relation: completed confined-ch-width128-refinement capacity/precision study.

## 2026-10-31 — User authorizes width256 with a memory gate and 50k budget

Create a new active task for a fresh width256/fourheads(D64), spatial256feature
operator and fixed50k SOAP budget after the192/30k study. Keep four cross blocks,
three FiLM layers, FP32/ordinary, beta2=.9, axis cap512, LR schedule, B16/Nt16,
bank/physics/constraints/metric and runtime-seed policy. Cap512 already covers
the new512wide FFN axes; the1536wide time-output axis remains excluded. Do not
change the GPU, reduce the batch, silently mix precision, tune seeds or import
previous learned states. User explicitly requires GPU-fit confirmation first.

Reuse/generalize the research-only gates/runner with explicit experiment case
metadata, retaining the prior192CLI behavior. Audit actual production25updates
and preconditioner refreshes plus independent CPU replay before starting50k.
Compute a conservative disk budget for50paired intermediate states; keep all
old runs. Retain30k native and dense61metrics to compare capacity at a common
budget, then report256/30k->50k as extra-training benefit. Reject attributing
192/30k versus256/50k differences solely to architecture. No automatic default
promotion or best-heldout checkpoint selection. Relation: new
confined-ch-width256-50k task, explicit current user instruction.

## 2026-10-31 — User switches to width192 and expanded bank, cold50k

Stop the owned256runner/trainer as explicitly requested, preserve40000complete
model/SOAP pair and40900partial logs, and cancel its50kdownstream pipeline. Close
the previous task by user switch, not original-objective completion. Test doubled
512->1024geometry inputs using existing immutable checked bank; no reason to
recompute operators or solve training trajectories. Retain accepted draws16..23
as the exact same reserved physical domains and16originaltraining monitors.

User supersedes the proposed30kbudget with explicitcold50k. Preserve width192/
Fourier96directions/fourD48heads, FP32ordinary, SOAPb2.9cap512, B16/Nt16 and all
physics/loss/LR/seedpolicy. Initialize exactly as prior192coldrun, not continuation.
Retain30kcheckpoint/dense61comparison versus192/51230k; report added50ktraining
separately. Expanding randint support changes condition-ID draws, so reject a
false identical-draw-prefix requirement; audit actual newdraws/globalkeys and
no heldout overlap. Preserve time stream and exactsame initial arrays. Native
validation IDs are relabeled1024..1031, so use checked draw mapping and immutable
hardlinked dense61view, not unchecked numeric-index aliases or newreferences.

Require CPUconfiguration/bank/label/reference/storage and full1032bankGPU25step
FP32finite/IR/memory plus independentCPUreplay gates before coldlaunch. Reject
changing architecture, priors, point density, optimizer, seed or default while
isolating bank coverage. More inputs need not improve reused8development-error;
no fresh-test or multi-seed claim. Relation: confined-ch-width192-bank-growth.

## 2026-10-31 — Explain duplicate cold compilation without perturbing bank control

Preflight compiles541.6s, then the separate productionprocess firstupdate spends
~549.7s including compile; original192/512firstupdate504.2s. Actual JAX0.10.1
persistent cache directory isNone, so cache-enableTrue alone does not build a
cross-process cache. Fullstep network/PDEJVP/parametergrad/SOAP compilation and
GEMMfusion alarms are verified; exact codegen/autotuning/SOAP cost not isolated.
PaddedNx/degree also changes with bank growth, preventing unchanged-shape reuse.
Record the overhead and continue the current experiment after compile finishes;
reject restarting the nowrunning control or changing compiler/SOAP/numerics just
to improve startup. A future shared compiled entry/persistent-cache improvement
must verify identicalHLO/cache hits and fresh model/optimizer state; cache setup
alone does not guarantee reuse across different programs. Reference: official
JAX persistent-compilation-cache documentation and local installed source.
Relation: confined-ch-width192-bank-growth, status/compile explanation.

## 2026-10-31 — Assess online geometry inputs without changing the active control

User defers a joint larger-network/larger-bank experiment until the current
192/1024cold50k finishes and asks about continuously sampled geometry inputs.
Keep that run unchanged. Distinguish geometry/operator/known-input generation
from reference trajectories: online physical training needs no evolved labels.
Historical six-worker512input preparation takes129.56s, but its cached metric
is not the current linear-stable metric rebuilt during loading. A lightweight
CPU-only three-input/nine-build production metric probe measures0.516s/build;
combine stage costs only as an estimate, not a measured online pipeline speed.

For later evaluation, prefer asynchronous generation into a bounded refreshed
pool with reuse over a synchronous all-fresh B16 each update; the estimated
producer throughput is far below GPU input-use throughput at current resources.
Visible96logical CPUs have a12CPU cgroup budget, so do not promise unlimited
worker scaling. New values need fixed padded shapes/dtypes and explicit overflow
handling, not per-geometry JIT recompilation or silent clipping of the prior.
This is a deferred design proposal, not an implemented/default sampler or proof
of lower validation error. Relation: confined-ch-width192-bank-growth.

## 2026-10-31 — User requests25k continuation with asynchronous rolling geometry inputs

User explicitly supersedes waiting for the192/1024cold50k endpoint: stop that
run and import checkpoint25000 into an online-geometry continuation. Owned
runner339235/trainer346501 stop by SIGTERM06:08:33Z, last26900logged/26500evaluated;
preserve all artifacts and close that control by user switch, not50kcompletion.
Restore the paired25kmodel and SOAP state including schedule counters; retain
the existing total50kbudget, all physics, architecture, loss metric and reference
cohorts. No learning-rate restart, weight-only warm start or default promotion.

Implement optional input-only asynchronous CPU generation and bounded rolling
pool; initially1024old inputs, replace32slots every100updates with6workers and
bounded prefetch. Consume a deterministic generated order at fixed refresh
steps, waiting explicitly if necessary rather than letting completion timing
choose training inputs. Separate frozen16monitor/8validation payloads from
replaceable training slots. Use fixed declared padding with hard overflow errors,
no biased retry/clipping for an oversized valid geometry. Never solve training
PDE/FEM trajectories or store an unbounded new bank. Extend strict continuation
only for an explicit paired-checkpoint path and declared online sampling option;
preserve legacy complete-parent behavior and direct-path provenance. Verify full
state import, PDE/operator/metric parity, label isolation, deterministic refresh,
actualGPUfinite/headroom and measured producer throughput before full launch.
Relation: new confined-ch-online-rolling-pool task, explicit user scope switch.

## 2026-10-31 — Gate rolling inputs in the production process and retain compiler limits

CPU production producer64input/6worker gate passes at5.66inputs/s, exact paired
25kstate/counter25000 and two legacy-mesh comparisons pass. Gmsh's copied .venv
Python binding lacks its native symbol, so use the existing explicit meshing
interpreter for Gmsh/NumPy only; no DOLFIN/FEniCSMPI integration or package change.
Workers explicitly set JAX platform configuration toCPU, in addition to process
environment, because JAX may be imported before a spawn initializer runs.

Use the first25actual updates of the same canonical production process for
GPUfinite/precision/headroom/timing gates, retaining those valid updates. Reject
another separately compiled throwaway probe, which duplicated~9min startup in
the previous control. Shapes1536/128 support online variation with strict overflow
failure; they are larger than the old1353/97empirical bank maxima. Zero-padding
preserves the physical graph/objective, but changed shapes can change FP32
reduction kernels and SOAP trajectories. Initial96score parity is checked;
that alone does not make historical fixed-bank versus online results a fully
isolated sampling ablation. Such attribution would require matching padded
shapes and continuation budget; no extra control is authorized or queued here.
Relation: confined-ch-online-rolling-pool implementation and experiment limits.

## 2026-10-31 — Fresh width256 rolling-pool run and approved snapshot cleanup

User explicitly requests cold50000updates with width256 and online rolling
inputs after replacing GPU with RTX6000D/85651MiB. Previous192online process
exited after32900logged/32500evaluated; close by scope switch, retain paired32000
and all online artifacts rather than claiming completion or restoring its state.
Reuse only known geometry/operator inputs in the initial1024pool; allow explicit
origin_step0 without continuation and retain deterministic fresh-geometry stream,
fixed evaluation payloads, physics, FP32ordinary, SOAPbeta2.9 and batching. Reject
weight-only warm starts and unmeasured default promotion.

Before deleting, present exact249-file plan in three inactive fixed-bank runs;
user approves it explicitly. Delete only paired nonessential snapshots and their
markers after checking unchanged inode/size/mtime and all13protected groups.
Measured6166249472bytes recovered. Keep all logs/config/source/initial/final
weights and every data/reference file; no broad directory/cache deletion. New
run checkpoint_every5000 limits future growth to10paired groups, plus final and
initial states, without deleting new checkpoints. Relation: confined-ch-width256-
online-cold50k, cleanup proposal/receipt and archived previous online task.

## 2026-10-31 — Plot explicit history coverage beyond25k

The current256online cold run passes25k, where the192online continuation adds
a fifth exact same-budget record; the earlier four-row plotting assertion is
therefore invalid. Determine per-run availability from recorded first/last
global steps, require exactlyone record for any target inside that interval,
and report stages notyetstarted or alreadyended explicitly. Keep eachcurve at
its observed start/end and clip to requestedbudget, with no interpolation or
last-value extension. Require the currentrun's endpoint record. Preserve full
raw histories and add a recent8kzoom from the same points. Reject silently
dropping stopped controls or fabricating an onlinecoldprefix before25k.
This changes research reporting only; training/config/physics/default unchanged.
Relation: confined-ch-width256-online-cold50k, convergence refresh past25k.

## 2026-10-31 — Close cold50k at the fixed budget and show field-error strata

The fresh256online run completes50000updates and independentCPU actualinput/
RNG/state/24field replay passes. Report model_final.eqx at the prescribedbudget,
not the lower49.5kdevelopment-score record; no heldoutcheckpoint selection or
defaultpromotion. User requests physicalfields. Select low-error, uppermedian
and maximum-error geometries from the same8reserved development cases, label
this error-stratified selection explicitly, and show all five savedtimes with
reference/prediction/absolute-error rows. Include the worstcase rather than
claiming allterminalerrors below10%.

Reuse original-mesh area-weighted display interpolation and analytic hole masks,
with shared phase/error scales across all8cases. Recompute scores on unchanged
cellvalues/areas, not displaypixels. SavedFP32 hardIC differs from FP64reference
by rounding; bound the initial absolutegap by4compute-dtypeeps and record the
measured gap. Keep previousFP64 gallery semantics separate, no changed training
math or regenerated reference. GeneratedPNG/PDF remain external toGit.
Relation: confined-ch-width256-online-cold50k completion and field gallery.

## 2026-10-31 — Promote the accepted online geometry-operator result

The user accepts the completed width256 online cold50k physical fields and asks
to retain this result as the case's SOTA. Promote the opt-in canonical operator
preset to that exact cold numerical recipe, with the fixed50000-update final
model as its recorded checkpoint. Preserve the separate single-IVP30window
default and the original mild operator as an explicit historical preset. Move
historical inheritance to the preserved baseline before redirecting the public
operator config, avoiding a circular dependency or silently altered controls.

Reject selecting the lower49500 development metric, changing the physical
problem/optimizer, running new training, renaming external artifacts, or treating
this single-initialization reused8geometry native comparison as a fresh local-FEM
or statistical stability result. Generated media/weights stay outside Git and
all artifact loading remains by direct path. Relation: confined-ch-operator-sota;
supersedes the prior no-promotion status for this operator only.

## 2026-10-31 — Separate rolling residual-point pools from condition sampling

The user asks to extend bounded background production to the fixed-domain
electropolish/melting core+halo sets. Source inspection confirms both canonical
NOs already draw fresh initial conditions but cycle32static spatial subgraphs.
Exact existing-RNG coverage is3938/4949free electropolish nodes and8172/2097152
melting nodes as PDE cores. Halo nodes participate in network/gradient evaluation
but do not contribute their own residual rows. This motivates a spatial-sampling
experiment, not a diagnosis that the existing low-error models are invalid.

Recommend a shared bounded input-producer/scheduler with a fixed-graph subgraph
producer: reuse immutable full graph/weights/BCs, draw uniform cores, gather the
complete residual dependency neighborhood, and refresh query/edge/mask metadata
together. Preserve all-times shared spatial preparation and online condition/time
streams. Electropolish query-to-curve nearest-index data must follow changed node
IDs; precompute that mapping on the full fixed grid. Learned encoder/prepared
features must still be recomputed inside parameter AD.

Reject blindly reusing the observed32entry padding maxima: new subgraphs can
exceed them and the old generic padding helper has truncation branches. For the
current six-neighbor melting graph, K256 gives proven caps1792nodes/1536edges;
use explicit fixed dtype/shapes, complete edges and hard overflow validation.
Generic residuals may require more than one halo layer. Consume predetermined
draw IDs independently of producer completion order, with separate PRNG streams
and bounded queues. Measure full producer/transfer/wait/compile costs before
claiming negligible slowdown or improved L2. Current RandomState core-only draw
is~41ms on the2Mnode grid, so wrapping the existing builder without examining
sampling/remapping is not automatically cheap; the alternative CPU selection
simulation is not a full pipeline benchmark. No runtime/default change or new
training in this assessment. Relation: core-halo-rolling-assessment.

## 2026-10-31 — Compare electropolish full/fixed/rolling residual sampling

User chooses electropolish and requests time/accuracy for allcoordinates, a
precomputed pool, and a rolling pool. Use three cold5000-update current NO
controls (Adam/B8/Nt4/width64/ordinaryFP32), one untuned common runtime seed,
identical model initialization, IC/BC/query condition and time streams, five
physical losses and LR. Preserve the original model, residual and defaults.
Uniform cores remain sampled on the original graph then Dirichlet cores masked.

Match fixed/rolling padding to a proven one-hop degree bound rather than old
observed maxima. Keep the old first32core draws, then deterministic fresh draw
IDs independent of worker completion. Background workers produce NumPy-only
geometry metadata, never initialize a GPU or cache learned network features.
Full mode uses complete free residual rows and the original graph weights.
Check subgraph core values against the full graph before training. All times
retain shared spatial queries and JVP. Separate producer/packing/transfer wait,
compilation, setup, warm updates and end-to-end cost; common padding may cost
more than the historical tight pool, so do not treat the old timing as matched.

Reuse existing64native/localFD reference inputs and fixed final checkpoints;
no heldout selection or new PDE/FEMtraining trajectories. Report phi and c,
pooled and terminal, with native and common local errors separated. Reject
claiming single-run statistical superiority or automatically promoting a new
default. Relation: electropolish-spatial-pool-comparison.

## 2026-10-31 — Retain GPU sampling measurements with a separate replay issue

All3matched cold5000runs, actual draw/state/time/condition parity,64native/local
evaluations and independent saved-field metric calculations pass. Full has the
lowest pooled mean error; rolling is slightly better terminally and~14%slower
than fixed in warm effective steps. Differences are small and one initialization;
leave SOTA defaults unchanged. Fixed/rolling share proven safe padding.

The additional CPU checkpoint audit fails at0.3167absolute despite exact inputs/
parameters. Source/NumPy probes localize the first large mismatch to composed
cross-attention; isolated identical-q/kv attention agrees CPU/GPU. Exact cause
unresolved; explicit/captured model, FP32/FP64, cuDNNFMHA/Triton flags and q/kv
barrier probes do not resolve it. Record an open reproducible portability issue,
retain all failures, and restrict this comparison to the verified GPU execution.
Reject silently relaxing the2e-5CPUgate, calling it passed, altering the neural
architecture/compiler/physics just to complete this sampling ablation, or
claiming backend-independent/seed-stable accuracy. GPU checkpoint replay passes;
the requested empirical time/accuracy comparison is complete, with this material
limitation explicitly linked. Relation: electropolish-spatial-pool-comparison and
issues/electropolish-attention-replay.md.

## 2026-10-31 — Compare melting spatial pools without changing the3Dproblem

User requests full/fixed/rolling controls analogous to electropolish. Preserve
canonical128^3graph, ellipsoid distribution, hardIC/latentL1PDE, Adam/B16/Nt8 and
shared time/spatial preparation. Fixed/rolling share proven1792node/1536edge
capacity; background workers prepare NumPy-only metadata in deterministic order.
Use an efficient uniform without-replacement core generator rather than a full
2Mnode permutation per fresh draw, and document its RNG change explicitly.
Both controls must share that generator and initial32sets. Rejected silently
truncating halos, changing the grid/horizon/physics or treating random full-grid
subsets as a full objective. Full training may accumulate exact mean-loss
gradients over complete disjoint spatial chunks before a single Adam update;
measure memory/cost and check small-grid equivalence first. Long-run scope must
be communicated from actual measurements, not inferred from2Dcost. Original
defaults remain unchanged. Relation: melting-spatial-pool-comparison.

## 2026-10-31 — User limits melting comparison to the two core+halo pools

Exact full128^3/B16/Nt8 probe finishes3updates,64complete32768core chunks per
update:15.44s warm effective/38.314GiB activepeak;5000estimated21.4hours. User
explicitly declines full training and requests fixed versus rolling only.
Retain the full probe/optional implementation as performance evidence, not a
full-budget accuracy control. Run both sampled modes cold5000with identical
model/Adam and actual condition/time streams, no other numerical changes.
Focused FP64 full loss/gradient/one-Adam identity passes. Initial FP32 loss/
gradient agreement but strict near-zero-gradient Adam step failure is retained;
do not claim bitwise trajectories from different accumulation orders.
Relation: melting-spatial-pool-comparison; supersedes3full-budget acceptance.

## 2026-10-31 — Retain measured melting pool results and record query sensitivity

Both matched5000cold controls and initial-state/actual IC/time/core/saved-field/
same-GPU1024query checkpoint checks pass. Fixed/rolling native8meanphase pooled
0.1631/0.4217%, terminal0.2218/0.2514%; warm12.737/13.247ms, about4%rollingcost.
Coverage0.3898->45.6869%doesnot yield lower final whole-field error in this pair.
Histories fluctuate and a single terminal selection doesnot establish stable
ordering or a unique cause; retain the canonical default.

An extra full-spatial PDE validation fails field invariance:65536versus1024
queries differ0.00577absolutephi at identical selected points. Input images/
initial latents match exactly; explicitencoded, inlineencoded, captured/dynamic
images and JVP/noJVP probes retain the gap. Cause unresolved. Preserve the failed
2e-5gate, record a separate reproducible issue and do not use those full-spatial
residual scalars to rank models or claim partition-independent precision. Do not
change production model/compiler/physics to finish this sampling comparison.
Measured same-path GPU results remain reviewable; no further work is queued.
Relation: melting-spatial-pool-comparison and issues/melting-query-chunk-consistency.md.

## 2026-10-31 — Publish accumulated operator work and diagnostic records

User explicitly requests committing and pushing current code and records.
Include accumulated confined-CH geometry conditioning/online rolling/SOTA,
electropolish/melting spatial controls, compact validation evidence and open
replay/query-consistency issues.335current text files total~3MiB; preserve
generated-media/array/weight exclusions and existing external artifacts. Use
existingdev (same tree as startingmain), commit -> regularmainmerge -> push
origin/main only. Reuse completed unchanged numerical checks; add syntax/schema,
staged-content and whitespace checks. Record accurate published refs in a final
memory update and publish it through the same workflow; do not self-reference
the containing commit. No new training/default tuning, deletion, history rewrite
or pushdev. Relation: current-code-publication.

## 2026-10-31 — Verify publication and close the memory record

Published code/record commit ae467463399994edd36d9b0f163a6c2c7f5f3a88onlocaldev
via regularmainmerge c359d7f80f39194e1eb66b6719f4b16a8d81ba07; origin/main exact
equality verified, main/dev trees identical and worktree clean.337changed text
files, no binaries;1851indexedfiles20.83MiB.148AST/156strictJSON/45config factory
checks and staged content/whitespace pass. Only2formatting-only source/Markdown
fixes, checked identical AST/texttokens. Reuse prior numerical gates including
their explicitly recorded unresolved failures; no retraining/default changes.
Archive the completed task and publish this accurate receipt through the same
devcommit -> regularmainmerge -> pushmain workflow. Do not embed the containing
commit's own ID or rewrite history to add it later. Relation: current-code-publication.

## 2026-10-31 — Explain geometry conditioning with actual point inputs

User requests an illustrated HTML on parameterized geometry and neural inputs.
Use actual currentSOTA point/measure arrays for several geometries, not synthetic
evolved fields or invented learned attention. Explain separate192x5boundary and
Nx3domain streams, physical arc/area measures, zero-measure padding, generic
normalized integral attention and same-geometry shared spatial preparation.
Distinguish geometry construction parameters from encoder inputs, neural input
from operator/loss payload, hard mass from no-flux graph, and geometry-dependent
point coordinates from shared coordinates across time. CurrentSOTA linear t/T
lifting and no latent-token bottleneck must follow source rather than earlier
research variants. Deliver a standalone offline file; the inspected visualize
skill excludes standalone-file requests, so no inline-fragment restrictions are
applied. Generated HTML/media stay outside Git with compact regeneration facts.
No training, checkpoint/default change or current-turn Git authorization.
Relation: geometry-operator-html-explainer.

## 2026-10-31 — Validate offline geometry explanation against source and browser

Deliver the Chinese standalone illustrated HTML with actual input geometries
0/256/768rather than invented learned outputs. Verify original192boundary rows,
normals/arcmeasures and1162/1229/1223domain points; weighted hardmass arithmetic
and equal output copies pass. Existing isolated Chromium/Playwright/Noto tools
exercise token clicks,3geometry/view switches,24normal arrows, local bonds,
time/rolling controls and scalar measure-splitting invariance. Desktop/mobile
390px has no JSerror/externalrequest/overflow. Correct a decorative normal line
intercepting clicks and a low-contrast caption, with no numerical model change.
Keep generated746KBHTML/PNG outside Git and retain source template/generator/
validation receipt. No new dependency, training/default or Git operation.
Archive completed task, no queued follow-up. Relation: geometry-operator-html-explainer.

## 2026-10-31 — Prefer a conceptual geometry explainer after user feedback

User finds the seven-section HTML too detailed. Make a separate concise
three-step illustrated page using the same real inputs: shape, point-map
conditioning, position/time query. Omit formula/tensor/optimizer details from
the primary explanation; retain the earlier technical version separately.
Return the main conceptual explanation directly in Chinese too. No numerical
or configuration change. Relation: geometry-operator-concept.

## 2026-10-31 — Keep the network schematic conceptual and query sharing explicit

User requests a simple diagram of regular-grid patch encoding and irregular-domain
boundary/domain point encoding, with cross-attention queries. Deliver Mermaid
instead of another detailed interactive page. Retain separate irregular stream
reads and equal fusion, and place time after spatial attention as in the current
separable implementations. A common diagram stage denotes the same design role,
not shared trained weights between examples. Regular-grid samples share a spatial
set/time vector within an update; different irregular geometries have their own
physical queries despite fixed-shape padding. Neither token type nor coordinate
sharing implies shared learned conditional features. No runtime/default change.
Relation: conditional-operator-architecture.

## 2026-10-31 — Recommend smooth constricted channels for geometry-only two-phase inputs

User asks for a meaningful changing outer domain without holes, randomizing only
geometry. Recommend a smooth contraction--expansion microchannel with fixed
upstream/downstream sections, fixed initial droplet in a common upstream region,
fixed material properties and fixed inlet flow. Start with throat width, taper
length and optional wall asymmetry; no random roughness, sharp corners or forced
breakup requirement. Geometry-dependent velocity is a response under fixed
driving, not an additional random condition. Confined cavities are a cheaper
alternative with potentially similar relaxed drops; branched channels are a
later, more difficult option. Physical plausibility follows primary microfluidic
deformation/phase-field studies; no training or breakup regime is established.

Current twophase2d remains prescribed periodic CH. A genuinely hydrodynamic new
case needs phase-to-flow feedback: propose low-Re coupled Stokes--CH first or
NS--CH if inertia is relevant. A frozen single-phase Stokes field plus advective
CH would only be an explicitly one-way pilot. Existing FFT/periodic-neighbor
derivatives cannot be transplanted to curved walls; nonlocal pair closure alone
does not impose velocity no-slip/contact angle. Open-channel phase mass obeys
boundary flux balance, so the closed-grid constant-mass hard constraint must not
be carried over indiscriminately. Model/BC/scales and reference validation remain
future implementation decisions, not silently selected defaults. Relation:
twophase-geometry-design.

## 2026-10-31 — Illustrate geometry-only microchannels without simulated claims

User asks to see the proposed channel. Draw a smooth compact-support wall
constriction and three example outer domains with identical inlet/outlet and
initial droplet. Main-panel later outlines show the same droplet schematically
at successive locations, explicitly not numerical solutions. Ellipse area is
kept equal in the sketch as a visual convention, not a validated conservation
result. Mark width/transition length and show centerline offset in the asymmetric
example. Use a compact responsive themed visual without parameter sliders,
physics equations or invented flow/pressure fields. No PDE, defaults, training
or Git change. Relation: twophase-channel-sketch.

## 2026-10-31 — Use independent inward walls and honor full NS coupling

User explicitly prefers independent upper/lower indentations with no offset
parameter and requires NS coupling. For a first common-bump family take
yt=H-at*b(x), yb=ab*b(x): width depends on at+ab and center displacement on
ab-at. Keep inlet/outlet straight/common, positive resolved minimum gap and
bounded slopes/curvature; common center/length first is a recommendation, not
an implemented restriction. Fix initial phase/materials/driving, with a common
smooth inlet-flow ramp and zero initial velocity as a compatible possible start.

Recommend full unsteady NS--CH as requested, retaining inertial terms while
choosing a manageable fixed flow regime. Earlier Stokes suggestion is now only
background, not a substitute. Matched density/viscosity is a prospective first
case retaining capillary feedback; extreme contrasts/breakup are later options.
Geometry-dependent velocity is a solution response. In a2Dfixed impermeable
channel, cross-section continuity makes mean axial velocity Q(t)/h(x), not a
complete velocity profile. Pressure/transverse flow/capillary feedback require
the coupled solve.

Mixed(phi,mu,ux,uy,p) is a proposed starting representation, with physical
scales and separate PDE components. First spatial AD plus validated nonlocal
second derivatives/time JVP can be a pragmatic hybrid; existing periodic FFT
and scalar regional-Neumann closure do not implement arbitrary-wall NS/no-slip.
Pressure-force/flux compatibility and capillary equilibrium need independent
checks before operator learning. No stable field-L2, training-time, automatic
NS-BC or full-nonlocal claim is supported. This turn is analysis only; do not
launch simulation or change defaults. Relation: twophase-independent-wall-nsch.

## 2026-10-31 — Clarify physical wall constraints separately from geometry tokens

User asks how an indentation changes flow through BCs. Explain stationary-wall
velocity Dirichlet u=0 on the actual upper/lower curves, fixed inlet velocity/
flow protocol and a compatible open outlet. Geometry changes where the same
wall condition is applied and which interior region solves NS. Pressure is a
response, not an extra prescribed wall pressure/force or throat velocity. Flux
continuity controls mean Q/h; viscosity and coupled momentum determine profiles.
Geometry tokens condition a NO but do not enforce its BCs; exact constraints or
explicit boundary residuals remain necessary. Neutral phase-wall and chemical
no-flux conditions are separate from velocity no-slip. No runtime BC is chosen
or implemented by this conceptual explanation. Relation: twophase-wall-bc-clarification.

## 2026-10-31 — Build a separate mild coupled channel pilot with explicit derivative scope

User authorizes trying the full NS--CH geometry-conditioned case with mild flow
and smooth walls. Add channel_nsch2d without replacing periodic twophase2d.
Matched rho1/eta.2, mean inlet.2, sigma.2, epsilon.05, M.0005, T6 are explicit
pilot units. Upper/lower amplitudes vary independently; compact C2 initial phase
is fixed in the common straight inlet region. No-slip/inlet/initial data use
generic lifting; hydrodynamic zero outlet traction fixes pressure, no extra gauge.
Phase and mu inlet reservoirs are(+1,0), walls/outlet natural neutral/no-flux.

Independent fully coupled P2/P1/P2/P2 FEM first-order exploratory runs complete,
with flux/area checks but phase time-step discrepancy2.51%pooled, above the
predeclared2.5%maximum-time gate. Switch production reference to BE-started BDF2,
retain all exploratory arrays, rerun the same space/time controls with explicit
physical identities. No gate relaxation or metadata retrofit of the early files.

For spatial training, investigate physical-node QR-GMLS Laplacians as a boundary-
compatible finite-neighborhood differentiation control with polynomial reproduction,
per Compadre's functional derivation. This is NOT the previous regional pair
operator, does not automatically impose no-slip/Neumann and does not inherit its
symmetry/energy conservation. Retain spatial first AD/time JVP and evaluate against
local FEM. Such a result cannot be advertised as validation of the old nonlocal
kernel. Implemented generic point encoder is reused without changing shared API;
local multichannel decoder preserves all5fields instead of the scalar convenience
decoder. No evolved labels enter training. Relation: channel-nsch-pilot.

## 2026-10-31 — Normalize hard lifting rather than encode future droplet motion

BDF2 reference gates pass with original thresholds. First5000Adam single-geometry
physics trial finishes but fails: phi41.99%, velocity38.63%, pressure63.08%.
Linear hard lifting multiplies the required phase correction by(t/T)*(x/L), only
~.05 near the initial droplet at t1.5. Try generic normalized gates1-exp(-t/.25)
and1-exp(-x/.05), with scales tied to epsilon/U and epsilon. This preserves only
known initial/inlet/wall constraints and contains no trajectory/reference fields.
Cold same-stream comparison is required; no accuracy gain is assumed. Keep
the missing optional lifting record as the documented linear pilot convention
and provide train_linear.py, preserving old saved config/checkpoint arithmetic.
Migration compatibility rules read; no old artifacts edited. Relation: channel-nsch-pilot.

## 2026-10-31 — Remove the leaky-flow minimum using a standard streamfunction constraint

Normalized direct-velocity trial also fails5000updates(phi43.35%,velocity98.86%).
Independent GPU checkpoint replay and primal/JVP values agree to roundoff, but
measured cross-section flow falls from0.19995at the inlet to0.00180at outlet.
Thus a small sampled divergence loss has not ensured global incompressibility.
Preserve this failure and its audit; do not call lower loss an accurate flow.

Use the standard2Drepresentation u=(psi_y,-psi_x), with eta=(y-yb)/h and
psi=Q(t)*(3eta²-2eta³)+Q0*g(t)*(x/L)²*16eta²(1-eta)²*Npsi. This imposes only
flux/no-slip/inlet/initial constraints, not NS or any evolved droplet trajectory.
The freely learned correction can represent the remaining smooth admissible
flow; pressure/capillary feedback and inertial terms remain trained. Remove the
redundant continuity loss. Raw outputs become(phi,mu,psi,p), physical outputs
remain(phi,mu,ux,uy,p). Missing optional velocity record preserves both earlier
5channel direct checkpoints. Keep explicit legacy presets and old artifacts.

Try a modest width96/3decoder mixed model and SOAP on16geometry-only inputs,
with one known local-FEM evaluation geometry. This is a bundled operator pilot,
not an isolated accuracy attribution or a validated unseen-geometry population.
Recheck exact flux/divergence/BC/JVP and actual gradients before claiming success.
Relation: channel-nsch-pilot.

## 2026-10-31 — Retain the first channel operator as an accuracy-failed pilot

Cold16geometry/SOAP5000 streamfunction trial finishes: phi30.59%,u4.82%,p22.96%
on one384query local-FEM development geometry; terminalphi33.73%. Raw pooled
norms and physical-area-weighted norms are distinct.16.68mincold,52.89mswarm,
2.80GiBactive peak;62.29GiBallocator pool is not model peak. Canonical train.py
selects this actually tested operator recipe, without a SOTA claim. Preserve
both earlier failed direct controls and all reference/refinement files.

Independent GPU checkpoint replay, exact-flow constraints and all16actual
condition/time streams pass, but dispersed area drops0.15203->0.05587. At t1.5
weak phase balance.17551 greatly exceeds the integrated strong residual3.86e-5.
Decomposition shows AD-advection quadrature gap-.17545, versus mobility-scaled
Laplacian Gauss gap2.51e-5. Refining only diagnostic quadrature96x40->192x80,
holding encoder/model fixed, changes advection gap to+.02580 and retains weak
storage defect.17544. Central differences at3large-gradient queries agree with
AD to4.15e-5/6.23e-5relative. This supports collocation/integration aliasing as
a concern, not a large derivative error at those points or a unique-cause proof.

Do not attribute all error to GMLS diffusion, call the current phase field
accurate, or infer generalization/old-regional-kernel speed or accuracy. A direct
native coupled GMLS baseline and fully converged diagnostic quadrature remain
unvalidated. Before a larger network, prioritize conservative transport and
spatial collocation checks against the same frozen model/reference. No further
training is automatically queued. Existing artifact fields solid/solid_area
mean dispersed fluid, not solid; new output names are corrected without editing
old files. No Git operation or deletion. Relation: channel-nsch-pilot.

## 2026-10-31 — Isolate direct continuity plus GradNorm from the derivative scheme

User asks why the channel pilot did not use the established nonlocal operator,
then explicitly requests testing full direct NS--CH with GradNorm versus the
streamfunction constraint. Clarify time/spatial AD-JVP, streamfunction AD and
GMLS Laplacians; this temporary implementation did not establish superiority
over regional nonlocal differentiation. Curved geometry itself is not a barrier;
the old confined-CH example already uses regional pairs on curved domains.
No automatic adaptation of its closed natural-flux closure to velocity no-slip,
inlet reservoirs and outlet stress is assumed. Nonlocal Stokes primary source
Du/Tian1805.08261 supports operator-dependent feasibility, not this NS--CH case.

Run matched direct/streamfunction controls with the repository's existing
gradient-norm balancing convention, preserving the same derivatives/BCs/physics,
width96,SOAP5000,16geometry/B2,Nt4 and run seed. This is authorized new training;
regional-kernel replacement is a separate task, avoiding confounded results.
Use explicit phase,chemical,momentum,continuity(if soft),boundary groups; no
duplicate continuity loss for hard streamfunction. Balance full-network gradient
L1 norms using inverse norms/clip/stopped EMA, as in corrosion2d, not an assertion
of exact reproduction of the learned-weight GradNorm paper. Save raw losses,
weights/norms/state and actual draws; assess FEM L2/flux/area, not weighted loss.
Earlier uniform-weight streamfunction remains a retained reference. No Git or
cleanup authorization. Relation: channel-derivative-clarification.

## 2026-10-31 — Restart matched controls on 5090 and check integral boundary closure first

The user replaced the GPU with RTX5090/32GB during streamfunction compilation.
Retain the completed old-card direct result and interrupted stream logs, then
cold-start direct-GradNorm, stream-GradNorm and uniform-stream controls on the
new card. This avoids comparing timings across hardware or treating the
interrupted stream as trained. Record device identity and active peak separately
from the allocator pool; no model/precision/sampling reduction is required.

For the additional all-spatial-nonlocal question, first check the established
integral kernels on the actual channel with a CPU consistency/manufactured-field
probe. Corrected gradients reproduce linear fields and interior gradient/Laplacian
errors decrease under refinement, but a bare regional natural-flux Laplacian
fails the no-slip Poiseuille wall layer, and a closed negative-adjoint divergence
misses an open-boundary flux. Do not simply swap either into NS--CH or call
GMLS the original nonlocal integral method. A mixed-BC and pressure-stability
validation is required before a full nonlocal training comparison. This is
evidence about the tested closures, not a rejection of nonlocal derivatives.
Relation: channel-derivative-clarification.

## 2026-10-31 — Test phase-region balancing and partitioned loss updates separately

User observes phase L2 rising while velocity L2 falls and authorizes staggered
optimization/phase preconditioning, specifically emphasizing the small droplet
and interface. Extend the current task rather than replacing the pending matched
controls. Preserve their physics, inputs and derivative scheme. An inverse tanh
Jacobian emphasizes saturated phases and is not an interface indicator; do not
claim that melting's exact cancellation transfers to mixed CH.

First test two separate cold5000controls from the uniform streamfunction recipe:
(1) alternate phase/chemical versus momentum blocks every25updates for4000,
then1000joint updates, using lagged cross-physics factors and masking inactive
output-head updates; shared encoder/decoder and the global SOAP state remain
shared, so entire physical fields are not frozen; (2) retain half the full-domain
phase/chemical residual norm and allocate half equally to volume-normalized
droplet/carrier/interface regions. Regions use stopped current predicted phase,
not reference or future trajectory, with explicit minimum fraction. This is a
positive residual metric, not an exact coordinate transform or new PDE. Report
droplet L2/area as well as full phi L2; do not hide phase disappearance behind
region weights. Do not combine the two changes before these separate checks.
Relation: channel-derivative-clarification.

## 2026-11-01 — Isolate an actual phase coordinate transform in mixed NS--CH

User rejects region balancing as the preferred route and requests the melting
style output map followed by its residual transformation. Retain the five
completed controls as evidence, not successful interface solutions: stagger
phi26.77% versus uniform30.60%, but terminal phi is positive everywhere on3977
diagnostic nodes. Regions phi31.21% also loses the negative-phase core.

The quartic CH equation has no maximum principle. Saved local-FEM development
queries across all13times span[-1.1286841,1.0301374]; an ordinary tanh or amplitude
1.1 would exclude this reference. First test explicit amplitude a=1.25, with
finite latent initial coordinate atanh(phi0/a), preserving existing hard lifts.
This is a pilot output range, not a physical bound or reference trajectory.
Compare two cold5000uniform-stream controls: map alone and the same map with
transport residual multiplied by a/J, J=a*sech(s)^2. Leave chemical, momentum
and physical boundary residuals unchanged. The diffusion of mu does not factor
by J; retain its full inverse-J factor. Keep GMLS applied to physical fields,
without invoking a local nonlinear chain rule for a neighborhood operator.

Differentiate through the true Jacobian, unlike stopped region weights. Evaluate
J stably as4a*sigmoid(2s)*sigmoid(-2s); use an explicit minimum-J fail guard,
not a silent denominator floor or clipping. Report map saturation/J and physical
fields, not just transformed losses. No combined stagger/GradNorm/region change
in these first controls; no default/SOTA promotion, Git operation or deletion.
Relation: channel-derivative-clarification.

## 2026-11-01 — Preserve saturated map-only failure and isolate the pending transform

Map-only output reaches a nearly uniform1.25 at positive evaluation times;
phi46.56%,no terminal negative core, and near-bound fraction12/13. A newly added
FP32 inverse-J diagnostic then overflows during JSON serialization, stopping
the serial driver before the transformed control starts. This logging defect
is not evidence of a physical-field NaN or a completed5000run. Preserve its
logs, source and2500checkpoint; do not reset/restart just to conceal failure.

Fix only diagnostic arithmetic: compute nonzero-J reciprocals in hostFP64, and
report an explicit null/status if compute-dtype J underflows to zero. Do not
floor the training denominator or weaken its fail guard. Run the previously
unstarted transformed arm separately. Compare completed controls against the
complete uniform baseline; any map-only plot must retain its actual truncated
history and partial-checkpoint scope, with no actual-draw parity claim when
the failed run never published sampling.npz. Relation: channel-derivative-clarification.

## 2026-11-01 — Test monolithic discrete-time residuals on one channel geometry

The transformed5000control completes with phi30.5730%,terminal33.5464%,u4.8590%,
p20.8100%; Jmin.2786 and no saturation, but no terminal negative-phase core.
This scarcely changes uniform30.6001% and does not solve phase transport.
Independent replay is running. Do not promote the map as an accuracy improvement.

Next fix geometry(.12,.08),B1, retaining the same general point operator and
full NS--CH/BCs. Test one global-time network with backward Euler at the first
positive time and BDF2 thereafter. Derive each rate directly from physical
predictions at t_n,t_(n-1),t_(n-2); parameter gradients pass through every state,
without frozen predecessors. All current-time spatial derivatives remain the
existing AD/GMLS operators. A uniform dt=.05 is motivated by the independently
checked FEM .05/.025 time difference (max phi0.77%), not a new physics parameter.
Draw four interval indices from disjoint equal time strata, including the full
initial-to-terminal interval support, and log actual indices/times.

Use original additive output and uniform physical residuals initially; isolate
this from further coordinate/weight/stagger changes. This is a bundled
single-geometry/discrete-time experiment, not an isolated causal attribution.
It adds temporal discretization error, to assess alongside phase shape/area,
velocity and pressure against the same independent FEM. The .05 reference time
check does not by itself bound this neural/GMLS solution error. Do not invoke a
nonlinear time chain rule for BDF2, or conflate this with a sequential window
method. Online geometry pools remain deferred until single-geometry accuracy.
Relation: channel-derivative-clarification.

## 2026-11-01 — Prepare bounded online channel inputs while the accuracy run compiles

The user's overall goal explicitly requires background generation and rolling
replacement after the single-geometry stage. Prepare the input-only controller
and CPU checks during the pending BDF2 run; do not start online training or
claim geometry generalization before the single-geometry target is verified.
Reuse the established confined-CH protocol: stateless continuous geometry draws,
bounded spawned CPU workers/prefetch, FIFO consumption at fixed update counters,
fixed-shape/dtype slot replacement and frozen independent evaluation inputs.

This channel only needs two smooth wall amplitudes from the declared unchanged
uniform prior. Workers call the existing canonical FP64 geometry/GMLS builder,
then cast finalized inputs to the requested training dtype. No training PDE,
FEM trajectory, reference field, new kernel or boundary formulation is involved.
Fail on malformed payloads, worker errors or skipped refresh counters; never
prefer faster/accepted geometries or modify the prior silently. Log actual
draw IDs/amplitudes and FIFO slot versions, retaining bounded pool state and
initial/final input snapshots at existing external paths. No hashed loading,
Git/default promotion or deletion. Actual online optimizer training remains
dependent on single-geometry accuracy, not on the plumbing checks alone.
Relation: channel-derivative-clarification.

## 2026-11-01 — Probe mapped conservative phase transport after BDF2 fails

Single-geometry BDF2 finishesphi30.2276%,terminal33.7667%,u4.2158%,p21.8539%.
Independent replay passes, but at t1.5 continuous weak phase balance is.16675
while integrated strong residual is-.00502; the advection quadrature gap is
-.17169 versus mobility-scaled Laplacian Gauss gap7.38e-5. Time differencing
alone therefore leaves the earlier transport inconsistency unresolved.

Test a published nonperiodic summation-by-parts first derivative before further
training. Fisher--Carpenter NASA/TM2013-217971 AppendixA.1 gives the fourth-order
interior/second-order boundary diagonal-norm operator and its SBP identity.
On the existing mapped tensor grid y=b(x)+eta*h(x), derive contravariant flux
q_x=D_eta*psi, q_eta=-D_x*psi. Tensor derivatives commute, making their discrete
divergence zero; phase advection is h^(-1)[D_x(phi*q_x)+D_eta(phi*q_eta)].
Use the associated positive SBP quadrature for the integral identity. This
targets spatial derivative/integration aliasing using field values and actual
open-boundary flux, without a constant-mass prior or phase-region weighting.

First verify coefficient identities, smooth physical-field refinement, curved
wall/open-flux balance, and the frozen pilot's SBP-versus-AD velocity agreement.
Only then enable a separate single-geometry BDF2 transport control. Retain
GMLS physical Laplacians and existing NS/BCs initially. This is a structured
finite-difference transport experiment, not the original regional nonlocal
kernel or a proof of full NS--CH energy/mass stability. No default promotion,
physical-model change, Git operation or deletion.
Source: https://ntrs.nasa.gov/api/citations/20130011028/downloads/20130011028.pdf
Relation: channel-derivative-clarification.

## 2026-11-01 — Refine the successful conservative transport control with full state

Conservative single-geometry5000 completesphi7.7663%,terminal10.8663%,u3.6539%,
p11.7481%; it improves phase substantially but does not meet the complete target.
Independent audit is pending. Passive-advection sparse-exponential versus exact
mapped characteristics gives terminalphi8.50% at96x40 and4.03% at192x80; this
is an M=0/base-stream diagnostic, not the full NS--CH error or a universal bound.
It motivates resolution refinement before increasing network size.

After the parent replay passes, import its complete model AND SOAP state into a
new192x80run with total10000global updates. Preserve physical/BC/model/optimizer/
time/transport settings, seed and global PRNG/LR counters; explicitly permit
only spatial resolution change. The geometry encoder quadrature also refines,
so replay parent fields with its original config, then measure the pre-update
field change with refined conditioning. Never claim those fields are identical
or silently reset moments. Model leaves remain compatible. Predicted active
memory~4times the measured1.60GiB is within the5090/32GB budget; measure actual.

Implement a direct-path, new-run continuation contract (strict or explicit
resolution refinement), validating complete parent files/config/replay. Read
docs/migration/README.md first, as required; old paths/formats are retained.
No online input/GradNorm/stagger state recovery is assumed. Online geometry
training remains a later cold-start experiment unless separately implemented.
Relation: channel-derivative-clarification.

## 2026-11-01 — Validate the near-target operator on denser independent FEM queries

Current reported neural errors use384midpoint queries. Before declaring the
single-geometry10%target met, evaluate the frozen refined checkpoint on96x40
interior queries. Regenerate the same predeclared FEM space/time trio at those
queries and rerun its unchanged independent gates; export density changes no
PDE, physical parameters or mesh/time choices. Keep the old reference/gate files
unchanged and write a separate explicit data directory.

Prepare the serial driver now, but execute FEM only after the refined GPU run
and its independent GPU audits finish and no GPU process remains. Use the
isolated fenicsenv interpreter for solves, then the JAX environment for frozen
checkpoint evaluation. Dense reference fields are evaluation-only and never
enter the optimizer. This prevents a coarse diagnostic grid from hiding field
error; it does not establish unseen-geometry generalization. No Git/deletion.
Relation: channel-derivative-clarification.

## 2026-11-01 — Prepare opt-in rolling-input training without changing the live control

The conservative single-geometry run is close to the complete10% target, and
its full-state spatial refinement is live. Prepare the previously CPU-tested
rolling producer's canonical optimizer-loop integration while that run compiles;
keep it disabled in all old/live presets and defer actual online training until
the single-geometry assessment. This implements the already authorized second
part of the overall goal, not an additional geometry-specific network prior.

A cold opt-in run retains the existing initial bank and independent immutable
FEM evaluation inputs, starts bounded CPU prefetch, and replaces fixed slots at
predeclared completed-update counters. Log the actual sampled draw IDs and wall
amplitudes as well as slot indices/times; retain initial/final inputs and pool
state. Always close workers on exceptions, fail on skipped counters/invalid
payloads, and do not infer geometry identity from reused slot numbers. Reject
online continuation until full pool recovery exists. Independently reconstruct
the refresh/sample stream and final known inputs; no future fields or reference
labels enter the optimizer. Current model/PDE/residual/optimizer choices stay
unchanged. No Git action, cleanup or SOTA promotion.
Relation: channel-derivative-clarification.

## 2026-11-01 — Distinguish mixed CH scaling from eliminated continuous cancellation

The user's tanh question requires a narrower statement than saying CH diffusion
cannot cancel. In the implemented mixed network mu is independent, so Lmu has
no automatic map-Jacobian factor and the phase-only inverse-J metric can amplify
chemical fitting error. Its completed matched5000control givesphi30.57% versus
30.60% original, with no late droplet core. It is not promoted.

For the continuous constitutively eliminated equation and phi=a*tanh(s), let
J=a*sech(s)^2 and H=-A*a*phi-kappa*Delta(s)+(2*kappa*phi/a)*|grad(s)|^2.
Then mu=J*H+A*(a^2-1)*phi and Delta(mu)/J has an exact expression with bounded
coefficient ratios and no explicit division by J. Independently differentiated
2D physical fourth derivatives versus that factorization pass six FP64 cases
(a=1/1.25, three latent shifts), relative gap<=3.90e-14. This verifies algebra,
not a GMLS/SBP chain rule, NS/boundary closure or a trained accuracy benefit.

Standard a=1 remains incompatible with finite compact pure-phase latent ICs
and excludes this quartic reference's overshoots. A continuous eliminated
transform is a possible separate control; do not silently replace the current
mixed or conservative training equations or claim it already improves L2.
Inverse-J scaling emphasizes small-J bulk residuals as well, so it is not
intrinsically an interface-region weighting. Relation: channel-derivative-clarification.

## 2026-11-01 — Queue a finite strict continuation before online generalization if needed

The192x80 stage reaches global10000 withphi7.4055%,terminal10.0041%,u3.2137%,
p10.3988% on the old sparse diagnostic cohort. It narrowly misses the complete
target; do not round terminal10.0041% into success or start online training yet.
After independent physical replay and denser FEM gates/evaluation, use one
predeclared strict full-state continuation to20000 only if those dense principal
fields still fail10%. Keep the same grid/model/PDE/BCs/loss/SOAP/schedule/global
random stream; this tests continued convergence, not a new tuned seed/metric.
Re-evaluate the frozen result against the same already validated dense FEM.

Launch the cold online20k research recipe only after all four principal dense
metrics pass, otherwise leave the goal active and report the failed gate. The
queued orchestrator waits for existing FEM/GPU drivers and executes each stage
serially, preserving FEM/GPU exclusion, all artifacts and explicit direct paths.
This automation is a finite task driver, not a promise of convergence or an
infinite retry loop. Online generalization still requires actual unseen-domain
reference evaluation after training. Relation: channel-derivative-clarification.

## 2026-11-01 — Freeze16 unseen geometries before online training

The full goal requires generalization, not only one successful development
geometry or successful input replacement. Before the queued cold online run,
freeze16 independent uniform-prior wall-amplitude draws in an explicit external
manifest. Use a reserved sampling namespace, separate from the initial bank and
online producer. Record complete physical-family identity, exact amplitudes and
direct case paths; do not rank/select draws by model error or use hashes.
The trainer may read only geometry parameters to reject accidental overlap;
no evolved validation field enters the optimizer.

After online training/audits exit and GPU is idle, build the original three
space/time FEM references for every reserved geometry, using four isolated
CPU processes with one BLAS thread each. No FEM/GPU overlap. Apply the unchanged
per-geometry reference gates before any frozen-model evaluation. Fail loudly
on a solver/gate error rather than omitting a difficult sample.

First generalization assessment reports all16individual errors, mean/p90/worst,
pooled/terminal phi, positive-time velocity/pressure, dispersed fraction and
geometry-response amplitude/error in the common normalized query coordinates.
Use predeclared mean of per-geometry principal errors<10% as the population
accuracy estimate, retaining worst-case outcomes and the finite-cohort scope;
no uniform guarantee over the continuous prior. Auxiliary mu remains separate.
Any later optimization based on this cohort must call it development evidence,
not a fresh final test. Retain full references/predictions at external paths.
Relation: channel-derivative-clarification.

## 2026-11-01 — Diagnose the remaining pressure error using the declared traction BC

The dense one-geometry assessment isphi7.3469%,terminal9.9693%,u3.2536%,
p10.3346%; strict continuation is live. Before changing coupled loss weights,
probe a generic physical gauge correction on the frozen10000model. The existing
outlet BC is symmetric hydrodynamic traction0. At the straight outlet its normal
row is2*nu*ux_x-p=0; subtracting its quadrature mean defect through a spatially
constant pressure shift leaves every interior momentum pressure gradient and all
other fields unchanged, while enforcing the mean of that already declared BC.
This uses no reference pressure or extra point Dirichlet condition.

Compute this diagnostic on CPU while the GPU continuation compiles, and first
check physical primal replay against saved GPU queries. Compare pressure L2
before/after only for evaluation; do not select the shift by reference error,
change the live run, or claim a trained benefit. Exact original predictions and
failed evaluation logs remain preserved. If the correction is immaterial, leave
it diagnostic; if useful, a separately explicit pure field wrapper would need
momentum-gradient/boundary/parameter-gradient validation before adoption.
Relation: channel-derivative-clarification.

## 2026-11-01 — Keep outlet pressure-gauge projection diagnostic only

The frozen10000model CPU/GPU primal replay passes9.54e-7. A64point Gauss
outlet-traction-derived constant shift enforces the mean normal traction to
7.59e-19 but changes dense pressure L2 from10.3346% to10.3929%, slightly worse.
There is no useful gain; reject adding this wrapper/default or an extra pressure
Dirichlet anchor. The remaining error is not removed by that gauge correction;
this does not uniquely identify its cause. Original fields and all logs remain.

The existing raw all-time joint field diagnostic also includes a free initial
pressure against FEM's zero initialization. Keep that diagnostic rather than
rewriting it; label its scope and additionally report positive-time joint norms.
Principal acceptance continues to use the explicitly defined per-field norms,
with pressure/velocity at positive times. Relation: channel-derivative-clarification.

## 2026-11-01 — Prepare dual linear/log time features for the measured startup error

Strict continuation reaches~15000 with lower velocity/chemical errors but
slightly worse phi/pressure; longer training is not yet a remedy. Frozen10000
arrays show75.88% of positive-time pressure SSE in the first second. Late mu
error is not pinned to the original droplet support: that5.625%area holds only
.367%of late mu SSE. Do not add a decaying-IC ansatz or region weights from
this diagnostic.

Prepare a cold, opt-in general temporal-feature control inspired by the repo's
log-time coordinates. Keep one global network and all PDE/time-step/geometry/
spatial/lifting/output/optimizer settings. Retain raw t/T; split the existing
8Fourier directions into4linear-time and4log-time directions, each with the
same explicit maximum frequency2. The log coordinate is
log1p(t/tau)/log1p(T/tau), reusing the declared lifting timescale tau=.25.
This preserves feature width/model parameter leaves and late-time linear
features while resolving startup more finely. Missing optional time_embedding
record preserves old arithmetic/checkpoints. No solution/trajectory prior or
reference label enters the features; BDF2 still differences physical states.

Check legacy identity, analytic time derivatives, initial physical equality
and full new mixed-PDE parameter gradients before any run. Complete the live
20000budget first; only launch the new cold control if the single-geometry
accuracy gate still fails. The comparison against the staged old run bundles
initialization history and features, not an isolated causal superiority claim.
Relation: channel-derivative-clarification.

## 2026-11-01 — Check chemical-potential cancellation error before further architecture tuning

The prescribed20000stage endsphi7.7854%,terminal11.2528%,u2.8783%,p12.2500%:
lower sampled loss/velocity error did not improve the coupled physical fields.
Alongside the already prepared optional temporal control, probe the current
GMLS constitutive discretization independently of NN optimization. For a smooth
manufactured radial tanh of squared distance (no center singularity), evaluate
analytic Lap(phi), mu=A*(phi^3-phi)-kappa*Lap(phi), and analytic Lap(mu).
Compare GMLS Lap(phi), implied mu and phase RHS on actual96x40/192x80 grids.
This exposes cancellation amplification in mu, not a native NS--CH solution or
a boundary-condition validation; the manufactured field need not obey BCs.

Compare explicitly named degree3/4 and neighbor/positive-weight settings under
the unchanged condition_limit=1e9. Record rejected conditioning cases and their
errors, never regularize/fallback or change the live/queued configurations.
Check the analytic Lap(phi) independently with2D AD. A higher-degree option is
only a candidate if it actually passes conditioning and improves consistency
across translated interface locations; no trained-accuracy claim from this probe.
Relation: channel-derivative-clarification.

## 2026-11-01 — Prioritize validated GMLS order refinement over the unstarted time control

Manufactured192x80 consistency confirms degree3/36/weight16 has maxLap(phi)
2.545%,impliedmu5.183%,phase-RHS16.192%; degree4/48/weight12 gives.331%,.674%,
3.929%with maximum condition8.55e6 under the unchanged1e9limit. Degree4/36 is
rank-deficient (~5.8e20) and rejected. Degree4/48/weight16 is slightly more
accurate but has1.79e8condition; choose weight12 for the larger conditioning
margin, subject to a broader continuous-prior construction check. These are
manufactured consistency errors, not solution-error bounds.

The newly cold dual-time trial397307 is actually still compiling with an empty
loss file (zero completed updates). Stop it before the first update and retain
its initial model/optimizer/source/known inputs/logs and explicit interruption
record. Its two temporal-feature tests remain valid, but there is no trained
accuracy/throughput or failed-convergence claim. Its driver/watchers exit without
launching online/FEM work. This saves an uninformative old-operator trial rather
than changing two numerical factors together.

Next import the independently audited10000model+fullSOAP state (better physical
fields than20000) into a new explicit operator-refinement run with degree4/48/
weight12, preserving linear time features, grid/physics/model/optimizer/RNG/LR.
Only these declared operator settings may change; verify original and new
conditioning fields match exactly, since encoding does not consume GMLS rows.
Do not raise condition limits or silently reset moments. Online defaults stay
unpromoted pending actual accuracy and prior-range checks.
Relation: channel-derivative-clarification.

## 2026-11-01 — Test startup features cold after the isolated operator continuation misses

Degree4/48/weight12 full-state continuation completes15000: sparsephi7.5915%,
terminal10.5805%,u2.9344%,p11.1190%; the complete target remains unmet. All16
initial+1024online input operators actually pass in712.65s/fourCPUworkers,
maxcondition8.55e6 and polynomial error5.59e-11, no stored operator arrays,
PDE/FEM trajectories or finite-library training. This construction screen is
not a solution-accuracy result.

Retain the better-consistent checked operator and next run the already verified
dual linear/log time representation from cold10000updates, followed by the same
independent physical/dense FEM checks. Only if it meets the single-geometry
accuracy gate, start the corresponding cold online20k recipe and frozen16FEM
assessment. New combined initial/physical/PDE-gradient check passes123.548s;
construction-screen budget/prior/record-completeness guard test passes.004s.
No new region weights, solution-shaped prior, physics/BC/time-step change, or
reference label enters optimization. The comparison bundles cold initialization
history and input coordinates; do not infer isolated causal/seed-robust gains.
Relation: channel-derivative-clarification.

## 2026-11-01 — Strengthen final evaluation with genuinely off-grid queries

Direct KD-tree comparison finds all3840of the96x40midpoint queries coincide
with odd-index nodes of the192x80training grid. FEM solves/fields were independent
and never used in the loss, so their scores remain valid nodal accuracy evidence,
but do not claim spatial interpolation accuracy from them.101x43midpoint queries
have only1coincidence among4343nodes on the nominal geometry.

Keep the original frozen16manifest/parameters and reference files untouched.
Write a separate offgrid manifest with the SAME geometry draws/family and
explicit101x43queries; update only the pending degree4/dual-time online recipe's
validation path. No future validation fields have been computed/seen or used
in that online training. Replace its still-waiting reference watcher, retaining
its prior metadata/logs. Final post-online references include all16unseen
geometries plus a separate nominal-development trio on that off-grid layout.
Evaluate the nominal pressure/phase/velocity and the16case population separately,
keeping original per-field10%criteria and worst/response diagnostics unchanged.
This strengthens, not relaxes, the field/generalization evidence. No training
PDE, geometry prior/draw, output mapping or optimizer change.
Relation: channel-derivative-clarification.

## 2026-11-01 — Finish dual-time control and check temporal consistency before further tuning

Cold degree4/dual-time10000 completes: dense phi20.8607%,terminal22.8635%,
velocity3.7190%,pressure24.0519%,chemical151.369%. All physical/replay checks
complete, but accuracy fails; its driver and unseen watcher exit without online
training or FEM. Retain every file and the negative outcome. Best development
result remains the linear-time degree3 global10000 model, not this cold control.

Before another optimizer/coordinate choice, compare BE/BDF2 rates of that frozen
best physical network against its analytic time JVP at identical interior sites
and positive times for dt .1/.05/.025/.0125. This measures only the time
approximation of a known differentiable field, not solution/reference error or
a reason to relax acceptance. In particular, test whether startup velocity-rate
truncation is material before proposing time refinement to address pressure.
No output/physics/BC/optimizer change; the exact continuous CH tanh identities
remain algebraic evidence and do not override the failed mixed training control.
Relation: channel-derivative-clarification.

## 2026-11-01 — Isolate BDF2 time refinement with the complete best model state

The frozen-network probe finds dt.05 relative physical-rate errors phi1.2453%
and velocity2.8490% against analytic time JVP; dt.025 gives.3231%/.7241%,
and dt.0125 gives.0816%/.1841%. At startup t1 the velocity-rate RMS difference
falls.00640->.00182. These are field-rate consistency measurements, not proof
that time truncation uniquely causes pressure error or a trained improvement.

Test only dt.05->.025 from the audited best global10000 state, preserving the
original degree3 spatial operator, linear time basis, physical predictions,
complete SOAP moments/counts, loss scales and all physics/BCs. New explicit
continuation kind=time_refine permits only a strictly smaller integer BDF2
subdivision; strict/operator/spatial contracts stay unchanged. Run5000new
updates to global15000 and perform the unchanged independent/dense field gates.
The cold online counterpart is conditional on those gates and retains the
frozen off-grid16manifest. This is a consistency control rather than another
output prior or an unverified claim for tanh/block preconditioning.
Relation: channel-derivative-clarification.

## 2026-11-01 — Prepare a physics-only frozen pressure-head diagnostic

Historical metric audit finds no saved intermediate checkpoint with all four
principal errors<10%; do not substitute checkpoint selection for a solution.
While the time-refinement run proceeds, prepare one finite diagnostic for the
remaining pressure bottleneck. Hold every phi/mu/velocity-producing parameter
fixed and vary only the last pressure-linear row/bias. Its momentum gradients
and normal outlet traction enter linearly, so the original pressure-dependent
loss is a positive-semidefinite quadratic in that row. Accumulate its exact
all-positive-BDF-node/full-grid statistics, normalized as the current loss,
using FP64 host accumulation after FP32 neural/physical evaluations. Optimize
the quadratic without evolved labels, then evaluate the frozen result.

Independently test feature/physical pressure and gradient identities and the
quadratic directional expansion. No pressure anchor/gauge/BC, loss reweighting,
phase map, physics or reference change. This is a bounded frozen-block probe,
not a proven remedy or a canonical training/default promotion. Queue it only
if the active time-refinement driver actually exits with the accuracy target
unmet; otherwise skip. Never overlap another GPU/FEM job or restart current
training to run it. Any optimizer termination/conditioning limitation remains
explicit; do not silently regularize the quadratic.
Relation: channel-derivative-clarification.

## 2026-11-01 — Pressure probe uses actual inputs and the completed finer-time state

Time-refinement reaches prescribed15000: developmentphi6.3676%,terminal8.2135%,
u2.8113%,p10.6508%, improving phase versus the imported10000state while pressure
still fails. Independent replay/dense checks are now executing. Use this complete
new phase field for the single frozen-pressure diagnostic, not the older7.35%
model. Stop the previous500587 worker while verified still waiting, with no
updates/GPU work, retaining its log/progress and an explicit interruption record.
Queue the new worker on the same training driver477932 and require its final
failed-gate state; skip if the online recipe actually proceeds.

Load the actual parent known_inputs.npz, validate its schema/ranges and cast as
in training; do not regenerate QR stencils for a fixed-field diagnostic. Save
probe/feature source snapshots. After optimizing the FP64 host quadratic,
re-evaluate every original FP32 neural momentum/traction residual; reject a
quadratic-only improvement lost through coefficient rounding. Only then load
FEM fields for evaluation. Pressure-basis/gradient/unchanged-field and quadratic
identity tests pass14.298s. No model/physical-field benefit claimed yet.
Relation: channel-derivative-clarification.

## 2026-11-01 — Check a thermodynamic pressure coordinate after the linear-head probe is negligible

The pressure-only probe actually completes all240BDFnodes/full15633spatial
nodes: physics objective.000368637->.000347449(5.75%reduction), actual FP32
residual agrees with the FP64 quadratic to6.5e-11; scaled Gram eigenvalues
.006996..16.535, no rank/regularization issue. Dense pressure10.59792%->10.59316%,
other fields exactly unchanged. This is a negative practical result, not a
solution or a reason to train that row longer. New finer-time dense phase is
6.33299%/terminal8.53774%,velocity2.85852%,pressure10.59792%; all replays pass.

Next isolate the exact output-coordinate alternative Pi=p+phi*mu with all
phi/mu/velocity parameters frozen. Product rule gives
  grad(p)+phi*grad(mu)=grad(Pi)-mu*grad(phi).
Physical pressure remains p=Pi-phi*mu, so outlet traction must remain
  -Pi+phi*mu+2*nu*ux_x (and unchanged tangential traction).
Do NOT replace the outlet condition with zero modified-pressure traction or
compare Pi to the original FEM p. The same four-output parameter tree is
retained, but the new config explicitly versions the pressure semantics; old
configs/checkpoints retain their old arithmetic. No solution prior, extra
pressure anchor, IC/BC/PDE/reference change, region weight or tanh bound.

Modified-pressure/capillary-force forms are standard in CHNS, e.g. Lethe theory
https://chaos-polymtl.github.io/lethe/documentation/theory/multiphase/cfd/cahn-hilliard.html
and Chen--Shen2016 https://www.math.purdue.edu/~shen7/pub/Che.S16.pdf . The exact
Pi=p+phi*mu identity here follows independently from this repository's force
convention; do not claim identical notation or proven PINO benefit from those
sources. Local AD first derivatives satisfy the product rule; this is not a
nonlinear GMLS product rule. Check neural physical-field/gradient/force/traction
identities and old-config compatibility, then run one frozen-coordinate fit
with the same all-time physical objective and evaluate original pressure only.
Do not promote the coordinate or resume online training without actual gates.
Relation: channel-derivative-clarification.

## 2026-11-01 — Retain original pressure and test deterministic full-time coupled refinement

Frozen Pi=p+phi*mu fitting passes force/traction/derivative and FP32 residual
checks but fails accuracy: original physical pressure26.028% versus10.598%.
Its pressure-dependent objective.25777 is far above original.00036864. This
is a failure of the fixed existing basis under that representation, not proof
that the equivalent CHNS formulation is generally bad. In particular, Pi is
not necessarily smoother: constant mu and p already give interfacial Pi=p+mu*phi.
Keep the opt-in coordinate explicitly experimental and do not promote it.
Both frozen probes leave all other fields exactly unchanged and retain outputs.

Next reuse the standard SOAP->L-BFGS strategy from existing phase-field examples,
with ORIGINAL variables/loss/scales and the completed dt.025model. A separate
canonical train.py mode imports the complete audited parent, records its SOAP
state without pretending SciPy can exactly restart it, and optimizes all NN
parameters. Each objective/gradient averages every240positive BDF node over
fixed8time batches on the full spatial grid. All batches differentiate the same
current global network and its history states; this is gradient accumulation,
not time windows or frozen previous solutions. No evolved labels enter it.

Run one finite250accepted-step control, explicit FP32 neural gradients/FP64host
accumulation/SciPy, fixed positive tolerances and budgets. Compare accumulated
gradients independently with the monolithic objective, validate original parent
bytes/config/known inputs and explicit deterministic node support, then perform
actual full physical/dense field gates. Refinement input provenance must label
inherited stochastic records; do not claim new SOAP draws. Preserve every prior
artifact and do not claim exact L-BFGS restart support or default improvement.
Relation: channel-derivative-clarification.

## 2026-11-01 — Localize the constitutive residual without changing the live optimizer

Full-time L-BFGS actually passes production gradient/memory feasibility and
reaches175accepted steps. Loss decreases but development pressure~10.76%still
fails. The full240node objective has a dominant chemical-relation contribution
(~.00110 versus total~.00164), which is not established from a few random batches.
Leave the finite250control unchanged. In parallel use an isolated CPU-only
frozen-parent diagnostic to locate chemical residual versus time and known
initial support. Cache spatial preparation only for that immutable checkpoint,
then evaluate all240positive nodes and the actual saved operator/quadrature.

Require physical phi/mu replay against its saved GPU grid snapshots and a
5%relative match to the actual first full-objective chemical loss before using
allocation results. A failed CPU agreement gate stays a failure, never a
training weight or fallback. No evolved FEM labels, resampling/region objective,
physics/BC/output/optimizer change or new GPU/FEM overlap. The time bins are
reporting bins, not sequential training windows. This diagnosis will distinguish
a startup representation issue from evidence for simply training longer; it
cannot by itself identify a unique cause or an effective remedy.
Relation: channel-derivative-clarification.

## 2026-11-01 — Preserve the learned function while adding startup time capacity

The CPU-only constitutive allocation actually matches saved GPU phi/mu to
2.15e-6 and the first full-objective chemical loss to1.20e-7relative.53.03%of
chemical loss lies at t<=.1(1.67%of horizon),64.95%at t<=.25. The named initial
support fraction52.72%uses abs(phi0)<.999, i.e. the INITIAL TRANSITION BAND,
not the whole initial droplet; keep this definition explicit. These are
allocation diagnostics, not new loss weights or proof of unique causation.

Full-time L-BFGS completes250accepted steps/274actual complete objectives,
reduces loss10.93%, but development p10.800%/phi6.399%does not improve the gate.
Budget reached(status1), not convergence. Production activepeak8.291GiB and
inherited-input/full-time-support audit pass; independent field/dense checks
are still running. Do not spend another budget on an unchanged head alone.

Next test a small function-preserving temporal expansion, not a replacement
of the learned basis. Keep all8linear-time Fourier directions, add8log-time
directions using the existing explicit tau=.25coordinate. This doubles the
FiLM input17->33, adding9216weights(~3%of model). Embed the complete old time
matrix in its corresponding linear sine/cosine columns and initialize every
new log column to zero; copy all other parameter arrays exactly. Initial
physical fields and derivatives must replay before optimization. This differs
from the earlier cold4linear+4log control, which discarded half the linear
basis and did not preserve a learned function.

Version this opt-in initialization explicitly; absent record retains old
constructor/RNG/arithmetic/checkpoint behavior. The new refinement mode permits
only this declared capacity expansion from an audited LINEAR-time SOAP parent;
all physics/loss/scales/grid/dt remain fixed. L-BFGS intentionally starts new
history; never claim an exact SOAP-state transfer across shapes. Test exact
feature embedding, new-column gradients, cold initialization parity and real
parent field replay. Run one250step finite control only if the current driver's
unchanged dense accuracy gate actually fails. A new cold online counterpart
uses the same preservation of its original linear initialization, if the
single-geometry gate passes. No motion/solution prior, causal weighting,
region metric, IC change or time windows; no unseen labels generated/selected.
Relation: channel-derivative-clarification.

## 2026-11-01 — Correct the expansion target to the actual time-encoder MLP input

The focused transfer tests reject the first implementation before any new GPU
training: the real shared time encoder is eqx.nn.MLP, with the changing matrix
at time.layers[0].weight, not a single Linear time.weight. Source inspection
confirms its input17->33 and hiddenwidth96. The exact parameter increase is
1536weights(~0.5%of model), NOT the previously estimated9216. All subsequent
MLP layers and all other model leaves are copied unchanged. Correct the known
input-layer path and corresponding tests; retain the original failed test log.
The function-preserving sine/cosine column mapping and initial-zero-log argument
remain the same. No live training was restarted or initialized with the rejected
transfer implementation. Relation: channel-derivative-clarification.

## 2026-11-01 — Check actual trained-field operator errors before another capacity sweep

The function-preserving extension is active(physical initial replay0) and by
175steps remains close to the old full-time trajectory, pressure~10.74%. Finish
its finite control and audits. If it still fails, prioritize actual operator
consistency over another unmeasured architecture change: on the SAME frozen
best dt.025network compare GMLS3 and checkedGMLS4 Laplacians to exact spatial
AD on its phi/mu and velocity. No new field training/reference labels.

Use all physical grid nodes for phi/mu and a declared32x32interior subset for
velocity(third streamfunction derivatives), at fixed startup/late times. Compare
matched physical primals and independently manufactured derivative identities
before interpreting the norm differences. Report chemical-residual shifts and
mobility-scaled diffusion/viscous errors, not a native coupled-solution error or
unique-cause proof. Preserve all BCs/pressure definitions and do not assume a
nonlinear discrete chain rule. Queue only after the active driver terminates
with its unchanged accuracy target unmet; skip if actual online training goes
ahead, so no GPU/FEM work overlaps. Relation: channel-derivative-clarification.

## 2026-11-01 — Separate trained-field stencil error from precision and representation

The function-preserving time expansion completes250steps/276full objectives,
passes inherited-input/physical/dense audits, but dense pressure10.705%still
fails. Phase6.3595%/terminal8.5968%does not improve the best SOAP parent. No
online/FEM was launched; both finite driver and watcher exit normally.

The actual frozen-parent GMLS/AD comparison completes with primal gaps<1.7e-6.
Degree3phi Laplacian errors are14.7%at t=.025and22.2%at6; degree4reduces the
first to10.5%but leaves late21.96%. Velocity-Laplacian differences on the
declared1024points remain~26--51%. These are derivatives of the learned NN,
not errors against the physical solution. In particular unresolved NN curvature,
FP32 derivatives and stencil truncation must not be conflated.

Before another training change, freeze the same model AND encoder inputs and
compare original FP32 versus promoted FP64 jets. Then use a twice-refined
physical query grid and degree4stencils while retaining the ORIGINAL encoder
quadrature/context. Compare all stencils at identical declared1024physical
points/times, require primal and saved-field agreement, and retain condition/
polynomial checks. No retraining, labels, BC/model change or FEM/GPU overlap.
This diagnostic cannot demonstrate improved trained L2 or justify a nonlinear
discrete chain rule. Region balancing remains unadopted; plain bounded tanh
still excludes the existing quartic-CH overshoots. Relation:
channel-derivative-clarification.

## 2026-11-01 — Test spatial resolution after the matched precision/grid evidence

The frozen-grid comparison actually completes, paired physical gap8.02e-6and
saved GPU replay9.54e-7pass. On the SAME1024physical queries, promoted FP64
changes AD Laplacians by at most2.14e-5relative; it does not resolve the observed
stencil discrepancy. At t=1, degree4velocity-Laplacian difference falls38.52%
to7.00%on192x80->384x160query grids with original encoder/context fixed. At6,
it falls37.65%->6.84%; phi and mu differences also decrease. This supports
spatial resolution as a test direction, not a solution-error attribution or
assumption that higher degree alone will help. The FP32-named host stencil
record uses rounded FP32 field/coefficient values with FP64 NumPy summation;
it is not an emulation of the GPU reduction kernel.

Run one spatial-only384x160control from the best audited dt.025SOAP parent,
retaining degree3/36/weight16, full SOAP state, physical output, original loss,
Nt4, width96and original time embedding. Use existing kind=refine, global
15000->20000(5000newupdates), no extra API or numerical whitelist. This isolates
point density instead of bundling it with the degree4probe. Keep the FP32
policy: switching all training to FP64 has no support from this probe.

The Nt4single/B1memory estimate is~22GiB versus23.5GiB configured pool, not a
measured feasibility claim; retain a failed attempt if the actual full-gradient
path cannot fit. Do not silently lower precision, quadrature or batch inside
training. The explicit untrained online counterpart uses B1at the same Nt4to
keep the physics batch product fixed on32GB; it still samples continuously and
uses FIFO rolling geometry inputs. Only passing single-geometry physical/dense
gates may launch it. No region balancing/tanh/default promotion, reference
change, cleanup, Git operation or unmeasured L2 benefit. Relation:
channel-derivative-clarification.

## 2026-11-01 — Screen the refined online input prefix during compilation

The384x160single-geometry process597711is confirmed live in first-gradient
compilation; the warning is a CUDA autotuning timer, not a terminal job state.
Use spare CPU capacity for the existing input-only conditioning screen of its
explicit future online preset. Check all16initial geometries and802online
input draws, covering399installed refreshes plus2prefetched batches at size2.
Use four isolated NumPy/SciPy workers, one BLAS thread each, no GPU/JAX kernels,
FEM/PDE trajectories or stored operator arrays. This does not replace the live
rolling pool with a finite training bank or demonstrate solution accuracy.

Retain the actual finite family/draw/operator/grid report and run the existing
validate_construction_screen contract once complete. A failed construction
must remain a failure; no conditioning relaxation or draw rejection is allowed.
The single-geometry accuracy gate and complete unseen evaluation still apply.
No training/model/loss/reference/default/Git/cleanup change. Relation:
channel-derivative-clarification.

## 2026-11-01 — Diagnose global momentum closure before adding another loss

The refined input-only prior screen actually passes818constructions/451.38s
and the existing exact-recipe contract(maxcondition2.86e6,polynomialerror1.52e-10).
The384x160training gradient/SOAP updates fit32GB; at16750phase6.164%improves
but pressure10.889%still fails. Continue its fixed budget unchanged.

Probe the ORIGINAL best frozen SOAP model on CPU only. For matched density,
incompressible flow and sigma=-pI+nu*(grad u+grad u.T), integrating the original
NS equation gives R=[rho*int(u_t)+rho*int_boundary(u*(u.n))
-int_boundary(sigma*n)+int(phi*grad(mu))]/area. This is an exact continuous
constant-test weak identity, including all actual wall/inlet/outlet tractions;
zero outlet traction must not be silently substituted for its imperfect NN
value. Time BDF and spatial integration commute linearly for the fixed model.
Compare this with the volume mean of the actual GMLS momentum row, with original
and refined volume/boundary quadrature and saved-GPU physical replay gates.

Independently validate manufactured divergence-free polynomial fields, stress
signs, flat-domain exact integrals, curved-domain divergence theorem and pressure
gradients before interpretation. Primary stress/strong/weak reference:
https://jsdokken.com/dolfinx-tutorial/chapter2/navierstokes.html
Use fixed original encoder/context, no retraining, labels, FEM, new weighting,
pressure anchor or physical BC change. An unconverged quadrature/replay failure
must remain a failure. This research diagnostic does not yet add a conservation
loss, claim a unique pressure cause, or demonstrate improved trained L2.
Relation: channel-derivative-clarification.

## 2026-11-01 — Retain the weak-probe gate failure and refine quadrature

The independently manufactured flat/curved momentum theorem and pressure-gradient
unit test passes(0.292s). The actual CPU frozen-model probe reaches its final
quadrature check, but192x80->384x160volume agreement fails at t=.5and6 under
the PREDECLARED1e-4+5%criterion. Boundary192->384differences~3e-5..5e-5pass;
volume differences~3e-4..5e-4do not. Preserve its failed-gate.json/source/log and
exit1. Do not relax the tolerance or use this as a validated pressure diagnosis.

Repeat into a NEW directory, adding768x320diagnostic volume quadrature with
original model/encoder unchanged, and test384->768convergence at the same
criterion. Save all actual balance vectors even if the refined gate fails;
label them unvalidated instead of losing them. This is quadrature convergence
of a frozen field, not a new training-grid/default or physical-model change.
No additional loss is implemented. Relation: channel-derivative-clarification.

## 2026-11-01 — Prefer a checked viscous-flux operator over another conservation loss

The refined frozen weak-momentum probe passes unchanged gates: original-GPU
replay3.28e-6;384->768volume gaps<=1.83e-5and192->384boundary gaps<=5.37e-5.
At t=.5weak balance=(.000128,-.002347), and whole-grid GMLS mean=(-.000067,
-.001860); discrepancies are small. Do NOT add a global momentum loss from
this evidence or claim a demonstrated pressure cause. First failed quadrature
probe remains retained. Current fine training at19500still has pressure11.16%.

Next consistency diagnostic uses the exact Newtonian identity nu*Lap(u)=div(tau),
tau=nu*(grad(u)+grad(u).T), since streamfunction divergence is exact. Obtain
velocity gradients by the EXISTING first-velocity AD(psi Hessian), then apply
mapped SBP divergence to their stress flux. This requires no new output,
weight, pressure anchor or higher AD order. For y=b(x)+eta*h(x), use mapped
fluxes h*Fx and Fy-y_x*Fx with y_x=D_xY and J=h=D_etaY, giving the SBP geometric
conservation identity. Retain original GMLS phase/mu Laplacians and explicit BCs.

First verify constant flux/GCL, exact flat polynomial viscous derivatives and
curved-grid convergence independently; then compare the same frozen NN's flux
operator to exact velocity AD Laplacian on declared1024points. Only a successful
actual consistency result may justify one new training control. No production
PDE/loss/default has changed yet. Rao/Sun/Liu2020(https://arxiv.org/abs/2002.10558)
also motivates mixed stress formulations, but its extra learned stresses are
NOT implemented or assumed necessary for this smaller flux test.
Relation: channel-derivative-clarification.

## 2026-11-01 — Reject the measured SBP viscous flux; test mixed Cauchy stresses

The frozen viscous-flux comparison passes physical replay3.28e-6/primal0but
is NEGATIVE: at t=1GMLS error38.49%, original-grid SBPflux85.05%, refined SBP
19.54%. The latter is also worse than the previously checked fine-grid GMLS4
7.00%. Its manufactured/GCL test passes0.901s, but that does not establish NN
accuracy. Do not promote or train this flux operator. Research source remains
under docs/tasks, with no production switch added.

Try the established mixed-Cauchy-stress NS formulation instead(Rao/Sun/Liu2020,
https://arxiv.org/abs/2002.10558, Eqs3--4), not a new heuristic loss weighting.
Replace raw pressure by sigma_xx,sigma_xy,sigma_yy; p=-trace(sigma)/2exactly.
Hard streamfunction divergence makes only TWO independent constitutive rows
necessary: (sxx-syy)/2-nu*(ux_x-uy_y), and sxy-nu*(ux_y+uy_x).
Momentum uses rho*(u_t+u.grad(u))-div(sigma)+phi*grad(mu). Enforce constitutive
rows in the interior and on existing boundary queries; keep ALL original
physical BC losses, including velocity/pressure outlet traction. No extra
pressure/trace/divergence or duplicate traction loss. Scale stress equations
explicitly by existing pressure unit1; no learned balance/region scheme.

Add only194last-layer parameters at width96: copy every parent array, keep
phi/mu/psi rows, set sxx=syy=-parent_raw_p,sxy=0. This preserves all original
physical fields/derivatives before optimization; no stress teacher/FEM labels.
Cold counterpart uses the same original-function initialization. GMLS remains
for phi/mu; stress gradients use spatial AD first derivatives, with the same
existing highest psi-Hessian order. This is not all-spatial nonlocal NS.

Version the option explicitly and preserve absent-record checkpoint arithmetic.
Extend the audited full-time L-BFGS importer ONLY for this declared output
change, retaining parent SOAP state as provenance without shape-state recovery.
Use one250accepted-step/all240BDF-node control, exact parent inputs/scales/grid/
time features/physics. Check manufactured constitutive/momentum equivalence,
physical-state transfer, new-head/full accumulated gradients and strict parent
guards before GPU launch. Wait for the live spatial driver to finish its
unchanged dense gate, and run only if that gate fails. Then repeat physical/
dense audits; only a passing single geometry starts cold online/rolling inputs
and the full unseen cohort. No default promotion, physics change, cleanup orGit.
Relation: channel-derivative-clarification.

## 2026-11-01 — Equilibrate new auxiliary stress heads without moving the physical fields

Mixed-stress first full gradient actually completes782.30s; all240time nodes
and13parts are finite. By100accepted steps loss falls.46290->.04053but pressure
10.65%->38.95%and chemical29.33%->74.40%. Continue the original250budget and
independent audit; do not stop/restart it based on this early metric.
The isotropic sigma=-pIinitializer omits the known viscous stress, so its first
momentum_x loss.35119is a large new imbalance. Test a coherent auxiliary-block
initialization independently on CPU while the existing trial continues.

Keep phi/mu/psi/physicalp and every shared parameter fixed. Parameterize only
sigma=-pI+[[d1,d2],[d2,-d1]], with d1,d2linear in the frozen final feature basis.
The TWO momentum equations and interior/boundary constitutive equations are
linear in these two output rows. Assemble their EXACT existing weighted least-
squares quadratic over every240BDFnode and actual known inputs; no extra loss,
new weight or evolved label. A194variable finite L-BFGS solve equilibrates this
block before allowing all parameters to move. This is a standard block-coordinate
physics solve, not an interface/motion prior or external stress teacher.

First independently test quadratic/residual/gradient identity. Check frozen
pressure feature identity and saved-GPU physical replay; match the before-
objective to the ACTUAL first GPU mixed-stress objective's six relevant parts.
Recompute actual rounded six-output NS/constitutive residuals and physical
fields after fitting; require reduction, quadratic agreement and unchanged
physical replay before retaining a projected initialization. No numerical
rank/denominator fallback, hidden regularization or new training option yet.
If successful, a subsequent separate same250budget control may import the
verified stress-only checkpoint. Cold online joint training remains the same
mixed formulation; this auxiliary equilibration addresses extension of an
already trained model. Relation: channel-derivative-clarification.

## 2026-11-01 — Keep tanh conclusions scoped; gate any stress-head import explicitly

User rejects region balancing and prefers a genuine phase-coordinate/residual
transformation. Keep region balancing unadopted. Regular quartic CH permits
overshoots, so standard tanh would change the representable solution; the actual
saved development range is about[-1.129,1.030]. The earlier amplitude1.25 mixed
transport inverse-J control gives30.573% versus30.600%phase and predates SBP/BDF2.
It establishes no improvement for the newer6%model. Independent continuous CH
elimination identities are checked but do not justify a discrete nonlinear chain
rule or an untested change in boundary conditions. Primary maximum-principle
source: https://ems.press/content/serial-article-files/15928, introduction.

Continue the existing finite mixed-stress control and its independent audits.
Its250accepted-step sparse metrics show pressure28.29%, so it cannot be promoted.
For the separately running physics-only auxiliary-block fit, allow an optional
EXPLICIT full-time initializer record naming model/report/quadratic by absolute
paths only if all actual FP32 reduction/physical replay gates pass. Reconstruct
the output rows from the stored two coefficient vectors, compare every shared
array/phase/chemical/streamfunction row exactly and replay physical fields before
optimization. Copy the initializer evidence locally and repeat reconstruction in
the final input audit. Do not weaken isotropic-init audits for other controls.
If verified, run a separate unchanged250step budget; no hidden initializer,
optimizer-state recovery, reference labels, default promotion, cleanup or Git.
Cold online recipe remains unchanged and conditional on the full single gate.
Relation: channel-derivative-clarification.

## 2026-11-01 — Prepare a plain capacity control while the finite stress trial compiles

The equilibrated-stress GPU671008is confirmed alive/CPUbusy in first-gradient
compilation; do not restart or overlap it. Previous turn is progress: actual
auxiliary solve/reconstruction/GPUinitial replay passed and a finite control was
launched. Pressure remains the principal single-case gate. Previous constant-
pressure adjustment/frozen pressure-row fit do not help; earlier error allocation
puts75.9%pressure SSE in the first second, without proving a unique cause.

If the current finite driver completes with a failed dense gate, next try a
plain cold width128model with64spatial Fourier directions(128channels), four
heads, original8linear-time directions/maxfrequency2and otherwise original
four-output streamfunction formulation. Retain finest192x80GMLS3/36/weight16,
SBP phase transport, dt.025, all physical scales/losses/BCs and SOAP settings.
Run20000updates from fresh parameters/state; no stress heads, map, region,
GradNorm, stagger or causal weighting. This changes capacity and cold training
path relative to the staged96parent, so do not attribute any gain to width alone.
Use matching cold20konline counterpart if all single-case dense gates pass;
continuous prior/16slots/B2/Nt4/refresh2every50/2workers and frozen cohort stay.

This modest capacity control uses no new PDE or checkpoint semantics. The
original SOAPcap256covers its256-wide feedforward axes; do not alter optimizer
coverage. Actual full-gradient/optimizer memory must fit32GB, otherwise fail
without silently reducing model/batch/dtype. Preserve current finite results
and unknown outcome; skip the new control if its predecessor proceeds online.
No default promotion, reference labels, new reference solve, cleanup or Git.
Relation: channel-derivative-clarification.

## 2026-11-01 — Check exact viscous stress followed by GMLS first derivatives

Keep current equilibrated-stress250trial and queued plain width128cold control
unchanged. A CPU-only consistency diagnostic can test a distinct unmeasured
alternative while GPU work proceeds: compute tau=nu*(grad(u)+grad(u).T) from
the EXISTING velocity AD gradients, then reconstruct div(tau) using GMLS first-
derivative moments. Since streamfunction div(u)=0, the continuous identity is
exactly div(tau)=nu*Lap(u). No learned stress fields, auxiliary loss, pressure
coordinate, local nonlinear discrete chain rule or new BC is involved.

Earlier mapped-SBP stress divergence has worse measured consistency than GMLS
Laplacian, and remains rejected. That result does not test the QR-GMLS gradient.
Use the original scaled-monomial QR construction and weights/neighbor count;
first-derivative target moments are1/radius for x or y monomial, zero otherwise.
Independently check polynomial gradients, exact manufactured divergence-free
viscous fields on flat/curved domains and smooth refinement before evaluating
the actual frozen parent. Then compare at the same1024physical points/four times,
fixed original encoder, original/refined query grids and actual GPU replay gate.

Primary construction reference is the existing Compadre GMLS mathematical
overview linked in operators.py; the target-functional derivation is directly
checked. Keep source under docs/tasks, not a production operator/config switch.
If negative, retain it and do not train it. Even a positive frozen consistency
result is not native-solution or trained L2 evidence. No FEM/GPU overlap,
reference trajectories, default promotion, cleanup or Git. Relation:
channel-derivative-clarification.

## 2026-11-01 — Retain the negative GMLS exact-stress diagnostic; keep capacity trial next

Manufactured polynomial/viscous identity/refinement test passes.288s. Actual
frozen-parent CPU/GPU replay3.28e-6and primal0pass, but first-GMLS differentiation
of exact viscous stress is NEGATIVE on the original grid: at t1degree3/4relative
derivative discrepancy65.58/55.59%, versus existing velocity Laplacian38.49%.
Fine degree3stress-gradient17.33%still exceeds the earlier fine velocity-GMLS4
7.00%. The result is a frozen NN consistency comparison, not a physical-solution
error or a fundamental claim that first derivatives are harder than second.

Keep report/source/frozen fields at gmls-exact-stress-consistency-20261101;
add no production gradient option and do not train this variant. Current250
mixed-stress control remains running around200steps with pressure16.33%; finish
its unchanged budget/audits, then the already queued ordinary width128cold
control if the final gate fails. No PDE/loss/BC/reference/default changes,
cleanup, Git, or overall-goal completion. Relation: channel-derivative-clarification.

## 2026-11-01 — Reject completed equilibrated-stress control; begin plain cold capacity run

The250accepted-step/all240BDFnode equilibrated-stress trial completes1541.483s,
270objectives, final loss.009193, budget status1(not converged). Strict auxiliary
row reconstruction/copied evidence/input/time and physical replay pass; dense
3840FEMphi/terminal/u/p=6.8236/8.7079/4.0020/16.0643%, chemical34.8978%.
It improves on the isotropic stress control but is worse than the original
four-output parent. Do not promote it or start its online counterpart. Its
watcher exits without FEM. Keep paired actual curves/source/input checks.

The already authorized/validated plain width128cold20k control actually starts
only after that failed dense gate: driver685888/GPU700795, original4outputs,
GMLS3/SBP/dt.025, same physical PDE/BCs/scales/SOAP, no map/region/balance/stagger.
Actual saved initial optimizer equals fresh initialization in all254array leaves;
no continuation/refinement. Shared module imports resolve inside this independent
repository, not the sibling. Initial step0evaluation is not a trained result;
first training gradient compiles normally. Online/cohort remains conditional.

Additional saved-reference diagnostic keeps the accepted reference unchanged:
best15kpressure errors versus spatial-coarse/time-coarse/fine refs are10.7144/
11.0391/10.5979%; spatial-reference shift is nearly orthogonal to its NN error
(cosine.0108). This does not prove continuum error or justify selecting a different
reference to pass. Keep the actual fine FEM gate and10%threshold. No default,
new FEM solve, cleanup, Git or goal-completion claim. Relation:
channel-derivative-clarification.

## 2026-11-01 — Observe full width128updates; label monitoring grids explicitly

GPU700795actually finishes compilation and reaches400then800updates, including
many SOAPrefreshes, with no OOM or shape/dtype reduction on32GB. At500the actual
dense3840queryphi/terminal/u/p=14.0711/17.0627/6.6388/50.9599%; these are early
cold-training values, not the prescribed20koutcome. Continue the fixed budget.
NVML used memory24950MiB is process allocation/pool, NOT JAX active peak memory.

The new run monitors the dense reference directly, whereas earlier parent
training curves used384queries. Fix the research convergence plot to label each
actual query count and network width, with a legend outside the data axes.
Read counts from saved prediction payloads for completed runs; do not silently
relabel earlier curves as dense or compare different monitoring sets as matched.
Final acceptance still uses the separate common3840FEMassessment, unchanged.
This reporting-only edit changes no live training/model/operator/optimizer.
Relation: channel-derivative-clarification.

## 2026-11-01 — Validate geometry response at identical physical coordinates

Code inspection finds geometry_response currently centers fields at equal
normalized(x,eta)indices; its scope correctly admits coordinate-map effects.
This alone cannot prove conditional physical response: a geometry-blind ambient
field such as f(x,y)=y changes at mapped query coordinates. Strengthen the final
unseen validation BEFORE any online model/unseen FEM exists; do not change the
16reserved draws, primary own-domain queries or physical-L2thresholds.

Add an opt-in FEM diagnostic export at a shared physical query set. For the
nonnegative bump and independent inward amplitudes bounded by a_max, the channel
with both amplitudes a_max is contained in EVERY allowed domain. Use the same
101x43midpoint layout in this common subdomain; points are bitwise identical
across geometries. Export these fields from the SAME FEM trajectory, not extra
PDE solves. Require independent space/time gates for both original and common
query fields. Legacy FEM calls without the optional request retain old outputs.

Compute geometry-response error/correlation/amplitude at these identical
physical points and use that response for the already required beat-blind-mean
gate. Retain mapped-coordinate response separately. Phi/pressure at fixed points
cannot vary through query-map effects, giving a meaningful encoder-conditioned
response check. Derive/test corner containment including coarse faceted walls,
coordinate false-positive example, and rejection of failed common refinement.
No interpolation of reference trajectories, training labels, loss/model changes,
new geometry selection or weakened gate. Keep source/CLIcompatible, explicit
protocol metadata and all failed diagnostics. Restart ONLY the still-waiting
cohort orchestration watcher after code/tests pass; never restart the live GPU
training. No FEniCS/MPI while JAXGPU runs. Relation: channel-derivative-clarification.

## 2026-11-01 — Prepare a matched multiscale-time control after plain capacity fails

Plain width128cold20kfinishes with dense-monitor phi/terminal/u/p=4.9521/7.8083/
2.0919/13.2886%; independent final audits are still proceeding. The model improves
phase/velocity, but capacity alone does not solve pressure. Actual saved fields
put52.89%pressure SSE in t<=1s and72.14%in the spatial mean-error component;
these diagnostics do not identify a unique cause or justify a pressure gauge shift.

Only after the complete failed dense gate, try the EXISTING linear_log time
embedding with the SAME8directions(4linear+4log), scale.25taken from the known
lifting scale. Everything else stays the same as cold width12820k: four outputs,
GMLS3/36/16/SBP/dt.025/physics/BCs/scales/SOAP/RNG. The earlier degree3dual-time
trial was interrupted before any update; degree4combination and a short expanded-
basis L-BFGS result do not measure this matched full degree3control. This adds
no trajectory prior, parameters, residual weighting or new differentiation rule.
Physical BDF times remain unchanged; only decoder coordinates change.

Check same-backend initial arrays exactly and later actual condition/time streams
before attributing differences to the embedding. Use the completed linear-width128
run as the plotting baseline; generic finite-driver reporting gains an explicit
baseline path with its original default retained. Keep20kbudget/no early best-
checkpoint selection. Matching online counterpart remains conditional, with the
new fixed-physical response protocol and isolated FEM compatibility smoke before
any unseen reference solve. No default promotion, cleanup, Git or goal completion.
Relation: channel-derivative-clarification.

## 2026-11-01 — Verify common-query FEM export and start matched time-coordinate control

The plain cold width128 linear-time20k control completes all independent input,
physical and dense3840-query audits: phi/terminal/u/p=4.9521/7.8083/2.0919/
13.2886%. Training2941.741s, warm92.549ms, JAXactivepeak7156914688bytes.
Pressure fails the unchanged10%gate, so no online run or unseen FEM is launched
for it. Keep every artifact and its fresh-state initialization proof.

During the empty-GPU interval, two short isolated FEniCS API fixtures verify
optional common-query export: original fields have maximum gap0, both primary
and common shapes3x35x5. This is compatibility evidence, not a refined reference.
Physical config validation now lazily imports JAX-dependent initializer execution;
path/schema checks remain pure so exact saved configs validate in the FEM env.
The common-coordinate response gate has nine focused checks, including a mocked
reporting integration that is explicitly not trained/FEM accuracy evidence.

After the failed gate and FEM exit, start cold width128 linear/log20k. Actual
GPU initial model/optimizer bytes and all16known-input arrays match the linear
control exactly; only nonlogging config difference is time_embedding. Its
positive-time fields may initially differ because decoder coordinates differ.
Driver743953/GPU743956, watcher745579, new explicit common-query protocol.
The old driver685888/watcher686167 exit normally without downstream work.
Do not restart the live training because of compile warnings. Current goal is
unachieved; no default promotion, cleanup, Git or reference/acceptance changes.
Relation: channel-derivative-clarification.

## 2026-11-01 — Diagnose pressure spatial modes while matched training compiles

Keep the live cold linear/log control unchanged. A pure NumPy reporting probe
will decompose saved positive-time pressure error into the orthogonal constant,
physical-x, physical-y and remaining components under the same unweighted query
metric. Compare completed original15k and cold width12820k on identical dense
FEM fields/coordinates/times, with mean cross-section pressure profiles.

Reference values are used only to characterize the existing error, never to fit
an output correction, alter pressure gauge, select checkpoints or train weights.
Projection budgets and direct least-squares parity must close. This diagnostic
can distinguish smooth global pressure error from unresolved local structure,
not establish its unique numerical cause or prove any remedy. It introduces no
PDE/model/default/optimizer change and requires no GPU/FEM work or cleanup.
Relation: channel-derivative-clarification.

## 2026-11-01 — Honor the user's provisional near10percent pressure acceptance

The user explicitly accepts pressure close to10% if the strict threshold cannot
be broken. Communicated working interpretation: phi, terminalphi and positive-
time velocity remain<10%; pressure<=11% is provisionally acceptable, while the
strict<10% result is always retained/reported separately. This is a user-directed
acceptance change, not a numerical/model/reference modification or a claim that
11% is strictly below10%. Continue the already running fixed20k control.

If the strict current driver proceeds online, leave its pipeline alone. If it
finishes its budget/audits but fails strict accuracy, a serial online-only
follow-up may accept its final candidate under the explicit11%pressure rule.
If that final candidate also fails, the already audited original15k control
(phi6.333%,terminal8.538%,u2.859%,p10.598%) is the fallback recipe. Choose between
these two named final candidates, not among intermediate checkpoints/seeds.
Recompute their saved dense field metrics and check physical/input audit and
online recipe equivalence before any launch. Preserve original strict reports.
The fallback staged single and cold online are not a matched cold-start study.

Launch only cold continuous-prior geometry learning with bounded background
input generation/rolling16pool,B2,Nt4,2workers/replace2each50. No evolved training
labels. Existing16reserved geometries/common physical response/refinement/flow
checks remain, with provisional pressure assessed explicitly at final audit.
No old training restart, new pressure gauge, cleanup, Git or default promotion.
Relation: channel-derivative-clarification.


## 2026-11-01 — Stop automatic follow-ups after the user clears the goal

The user clears the automatic thread goal; get_goal confirms null. Do not mark
it complete or restart goal pursuit. Stop the4identity-verified orchestration
PIDs743953/745579/768053/768069with SIGTERM, retaining already-started GPU743956
single training so its progress is not discarded. ps confirms that training is
live under parentPID1 and all four schedulers are gone. No new online/FEM starts.

Publish explicit user-cleared scheduler progress records preserving prior state;
make memory/task/index resume require a new user request. The full numerical/
online objective is incomplete, not blocked/achieved. Leave task unarchived;
ordinary final training artifacts may publish, but independent final audits and
all subsequent experiments are no longer queued. No file deletion, Git history
or numerical/default change. Relation: channel-derivative-clarification.


## 2026-11-01 — Correct stopped-training state after parent sessions finish

The training child initially survived scheduler SIGTERM under parentPID1.
After reaping the4parentexec handles(all143), final verification finds743956
also absent and GPUempty. Intended retention failed; user informed promptly.
Session cleanup is the observed timing, not an independently isolated mechanism.
Do not automatically restart after the user-cleared goal. Preserve5k/10kmodel-
only checkpoints/logs(lastloss12100,lastfield12000); no final20k artifacts or
exact SOAP recovery. Correct all progress/task/index records to terminal rather
than retain the stale live claim. No online/FEM, file cleanup, Git or completed-
objective claim. Relation: channel-derivative-clarification.

## 2026-11-01 — Show the saved10k checkpoint fields on user request

The user asks to see physical fields after clearing the automatic goal. Treat
this as a bounded evaluation/visualization request, not permission to restart
training or online/FEM scheduling. Use the latest actually saved checkpoint,
ckpt_010000.eqx, rather than the later12k scalar log without saved weights.
Reload on CPU with exact saved config, reproduce its logged dense-FEM L2, then
use the existing field-gallery helper for phi/speed/pressure at0/1.5/3/4.5/6.
Rows are reference/prediction/absolute error with common per-field time scales;
display interpolation does not change metric queries. Preserve partial status
and exclude unprescribed initial pressure from pressure L2 as before. No new
FEM solve, training, default, cleanup or Git history change. Relation:
channel-derivative-clarification.

## 2026-11-01 — Plot positive-time pressure separately from unprescribed initial pressure

The first requested10k gallery is generated and inspected. Its t0pressure is
unprescribed; the FEM zero initialization versus neural unconstrained pressure
sets a large color range that obscures positive-time errors. Preserve that raw
all-time gallery. For the user-facing pressure panel, explicitly request
.5/1.5/3/4.5/6s and set display scales over exactly those selected snapshots.
Keep phi/speed at0/1.5/3/4.5/6. Pressure L2 already excludes t0; no metric change,
pressure shift, field clipping or alteration of saved values follows.

Add optional field/time selectors to the existing plotting helper, rejecting
unknown fields and absent/nonordered times. Missing selectors retain previous
plotting arithmetic. Exercise the real new request and default path; this is
plotting-only, not training/residual work. No training, FEM or goal restart.
Relation: channel-derivative-clarification.

## 2026-11-01 — Prioritize droplet shape and bounded minority-phase residual metric

The user explicitly requests stronger droplet emphasis or preconditioning after
seeing the10kfields, superseding the earlier preference against region weighting
for this bounded optimization task. Do not recreate the cleared automatic goal
or restart the old online/FEM queues. First quantify minority-fraction/interface/
zero-contour/IoU and local velocity errors from saved dense fields; keep original
whole-field L2 and report reference-defined masks only as evaluation metrics.

Pressure does not enter CH transport directly; it affects phi through solved
velocity and coupled optimization. Global pressure L2 alone cannot prove shape
causality. Test an explicit positive bounded diagonal residual metric, not a
strict tanh output that excludes observed quartic-CH overshoot. Let m(phi) be
sigmoid(-phi/tau), w=(1+alpha*m)/(1+alpha*<m>_interior). Use alpha24,tau.2,
interior quadrature normalization and retain every PDE point with positive
weight. First variant applies to phase/chemical/momentum rows, leaves BCs and
all physical derivatives unchanged. This is a loss metric, not an output map.

For deterministic L-BFGS, freeze m/w from the complete audited15kparent at all
240BDFnodes BEFORE optimization. Stop-gradient on model-dependent changing
weights would not be the derivative of the line-search objective; fixed parent
weights avoid that mismatch. Store exact parent phase/weights/time and audit
them independently. Same physical zero set, no reference-derived masks or labels
in training, no prescribed trajectory or changed mass/BC constraint.

Use existing canonical train.py/full-time refinement with an explicit narrow
metric-only parent whitelist; original missing-option behavior stays identical.
Compare same parent/budget/nodes against the retained original250-step finisher,
including shape/localflow metrics. Do not claim robust superiority from one run
or use earlier pre-SBP region controls as a matched result. No Git/cleanup/default
promotion or automatic geometry follow-up. Relation: channel-derivative-clarification.

## 2026-11-01 — Audit FEM droplet shape before interpreting weighted agreement

User questions whether the visibly plausible PINO flatten/rebound might expose
reference error. Treat this as steering the active bounded trial, not permission
to restore old goals/queues. Do not equate FEM agreement with established physical
truth. Existing globalphi/u/p FEM gates omit droplet shape and exclude chemical
potential from acceptance. Re-evaluate saved40x16dt.025/64x24dt.05/64x24dt.025
exports on identical3840physical queries using minority/interface/IoU/contours.
No new FEM runs while GPU refinement is active.

Saved-data audit shows FEM also stretches then rebounds: t4.5axis-width ratio
1.139(fine) versus1.597(PINO10k);t6.941 versus1.320. Terminal FEM space/time
contourmean shifts.723/1.222%R0 versus PINO12.095%R0; minorityq1.383/2.191%
versus23.617%. Thus measured reference changes are smaller, but two meshes and
two time steps of the SAME implementation do not prove exactness or rule out a
shared modeling/implementation error. Chemical8.8--9.6%pooled refinement changes
remain relevant to capillary balance. Weak/strong forms inspected: same +phi gradmu
residual, mu=A(phi^3-phi)-kappaLphi, conservative transport, matched material,
inlet/wall/outlet data; pressure convention consistent. Do not change physics to
force a reference match.

Also distinguish local-reference uncertainty, nonlocal discretization error and
network optimization. Existing independently checked manufactured192x80degree3/
36neighbor probe reports~2.3--2.5%Lphi,4.7--5.2%impliedmu,14.8--16.2%composed
phase-RHS differences. These are consistency probes, NOT direct nonlocal solution
errors or proof that this caused the observed deformation. Retain finite
weighted250trial as a test only; report its agreement conditionally and do not
promote it purely from global L2. Relation: channel-derivative-clarification.

## 2026-11-01 — Retain bounded droplet weighting as a minor-gain control only

The frozen soft minority metric completed250acceptedL-BFGSsteps/269objectives
from the exact audited15kSOAP parent, hit its budget limit(notconverged), and
passed independent inherited-payload/full240node metric reconstruction, model
replay/hardconstraints, dense3840commonqueries and shape comparison. All workers
exited; no automatic goal/online/FEM queue restarted. New phase/weights/time
artifact remains external; no default/SOTA promotion or Git/cleanup action.

Compared with the retained same-parent250step original-residual control, terminal
minorityq24.6510->24.4184%,interfacephi47.1877->46.5863%,IoU77.4956->77.6295%,
meancontour12.6603->12.3798%R0. Its own weighted objective drops22.32%, but shape
curves/contours nearly coincide. Do not present this as solving deformation or
strong evidence that a larger droplet budget is sufficient. Dense all-time
phi/u/p=6.3372/2.8550/10.9078%,terminalphi8.5165%;chemical31.0896%remains weak.
The trial applies to one geometry, with no multiseed/population inference.

User's FEM concern prompted saved spatial/time contour comparison: same-family
FEM also stretches/rebounds with smaller magnitude. Measured contour changes
are much smaller than the PINO/FEM gap, but they are consistency evidence, not
proof against a shared solver/formulation defect. New README guidance separates
reference/nonlocal/network error. Reference uncertainty and direct nonlocal
baseline remain separate scientific questions before attributing shape bias to
pressure or optimizing weights indefinitely. Bounded request complete; historical
broad channel accuracy/operator objective remains unresolved and inactive.
Relation: channel-derivative-clarification.

## 2026-11-01 — User authorizes finite geometry-online NSCH training

Latest user explicitly asks to try parameterized-geometry background rolling
training with the present scheme. This authorizes a NEW finite cold20k run,
not restarting the cleared automatic goal or old conditional scheduler/FEM
queues. Use existing width128/fourheads/linear-logtime preset, FP32/highest/
ordinary, original residual, streamfunction and mapped conservative SBP phase
transport, BE-started BDF2dt.025. SOAPinitiallr1e-3,beta1=beta2=.9,refresh5.
The minor-gain frozen single-case droplet metric is NOT carried into new
geometries; it has no online parent-weight recovery/support and was not promoted.
No new tanh/coordinate/BC/physical prior is introduced.

Cold continuous uniform upper/lower amplitude prior[.04,.14],fixedIC/driving,
16slotpool/B2/Nt4,2CPUworkers,replace2every50updates,prefetch2batches. At20k,
798newinputs are installed, up to802submitted including bounded prefetch.
Reuse actual matching802draw construction screen stress-online-prior-validation-
20261101.json: despite its historical name, physical/grid/GMLS/seed/bank settings
match exactly; it contains no neural architecture/stress field or PDE solutions.
Checks passed maximumcondition2.857e6 and polynomialerror3.58e-11. Do not repeat
that unchanged expensive screen or require the old abandoned <10%scheduler gate:
user now explicitly requests this pilot despite known shape limitations.

Use dense3840queryexisting FEM only for nominal development monitoring; reserve
existing16independent geometry parameters but do not imply solved unseenFEM or
population accuracy. Record droplet diagnostics as well as allphysical L2.
Launch one durable screen-backed finite runner via canonicaltrain.py, verify
cold initial state and actual rolling replacement, then independent saved-run
input/field audits on completion. No new FEM, next experiments, cleanup, Git or
SOTA promotion is authorized. Same active channel task, goal tool stays cleared.
Relation: channel-derivative-clarification.

## 2026-11-01 — Online pilot startup and real rolling inputs verified

Durablescreen809374.channel_geometry_online_20261101owns runner809375/train809379,
run20261101-5090-geometry-online-width128-01. After firstcompile, actual optimizer
updates run with finite losses. Cold model and completeSOAPinitial bytes exactly
match the previously audited coldwidth128run; actual config matches prepared,
12numericalsource snapshots and runner snapshot match. All16initial inputpayloads
validate; slots0/15and immutable evaluation payload independently rebuild exactly;
17reservedparameters excluded atFP32. Three focusedonline tests pass.573s.

Liveprefix checked through loggedstep1900: 37scheduledFIFOrefreshes/
74installednewinputs, exact stateless amplitudes/operator bounds/noPDEorFEM,
with subsequent completed optimizer updates. Full sampled-draw/finalpool/model
reconstruction remains a completion gate, not yet claimed. Firstupdate50refresh
wait0.011175s. Effective observed1000--1500speed
0.172322s/update includes monitor/rolling overhead. Nominal1000phi/terminal/
minorityq/u/p=10.289/14.467/28.810/5.955/40.444%; early single-development-geometry
metrics only, no converged/generalization claim. Keep prescribed20kbudget and
finite saved-run audits running; no midrun numerics change, newFEM, old automatic
goal/queue, Git/cleanup or SOTA promotion. Relation: channel-derivative-clarification.

## 2026-11-01 — Show current online pilot fields from fixed10k snapshot

User requests current results and physical fields while the authorized20k online
run is still live. Use latest persisted10kmodel, explicitly distinguish it from
live10.5k+metrics. Keep training intact; replay on CPUlimited to4cores, no second
GPU context or newFEM. Existing partial evaluator reproduces logged10kmetrics
within2e-6before publishing data. Plot nominal96x40reference/prediction/error at
0/1.5/3/4.5/6forphi/speed and positive.5/1.5/3/4.5/6forpressure. Exclude
unprescribedinitialpressure from flow metrics; zoom zero-contours at equal scale.

Also show fixed reservedmanifest indices0/5/11, chosen before reading their
predictions, with the same10kmodel and their own canonical192x80known-input
contexts. These are prediction-only geometry-response illustrations, not solved
FEMcomparisons or measured generalization errors. Validate finite shapes, actual
initialphi/velocity, no-slip/inlet and cross-section flux, retain rawphysical
queries before display-only linear interpolation. Keep all arrays/figures
external and source/compact receipts in repository. No default/Git/cleanup,
new training or oldgoal/queue action. Relation: channel-derivative-clarification.

## 2026-11-01 — Direct nonlocal NS--CH reference requested

User now explicitly asks for a purely numerical nonlocal reference to separate
PINO optimization from FEM/nonlocal discretization. This extends the same active
channel task, without restarting cancelled queues or modifying live training.
Start with the nominal geometry and frozen saved physical config, FP64 CPU only.
Use the current GMLS Laplacian exactly, GMLS polynomial-reproducing first
derivatives/evaluation for numerical unknowns, original NS--CH signs/BCs and
BE-started implicit BDF2. Since current PINO uses AD first derivatives and SBP
phase fluxes, a direct all-GMLS solver cannot be described as an identical
discretization. Record this distinction, pressure/velocity compatibility and
conservation diagnostics explicitly.

A coarser pressure node layout avoids assuming equal-order collocation is stable;
this is an experimental numerical choice, not a proved inf-sup result. Check
polynomial reproduction, the actual sparse Jacobian by independent finite
differences, nonlinear/linear solve residuals and refinement before calling its
trajectory a reference. No artificial compressibility, pressure smoothing,
changed outlet pressure/traction or unstated stabilization is permitted.
Published staggered meshfree NS work motivates checking compatibility:
https://arxiv.org/abs/1611.03911 and
https://www.sciencedirect.com/science/article/pii/S0021999122008191 . A failed direct solve remains a failed
control, not evidence for either PINO or FEM. Relation: channel-derivative-clarification.

## 2026-11-01 — Direct numerical pilot complete; retain explicit reference gates

The new all-GMLS CPU prototype reuses the current PINO difference-form
Laplacian (maxcoarse gap3.64e-12), original implicit NS--CH signs and
hydrodynamic traction BCs. Initial coarse layouts are NOT references: full
nodal pressure develops huge oscillations and stops at1.125; coarse-pressure
constraints miss fine divergence. A separate transient single-phase Stokes
fixture also exposes pressure/layout problems, so do not attribute these
failures to CH or optimizer error alone, or assert a uniquely diagnosed mode.

Interior pressure nodes (wall/open-boundary values reconstructed for original
traction) finish96x40/dt.025/T6 in535.58s, all240Newton solves<1e-8. Analytical
Poiseuille signs/outlet shear and pressure-anchor checks, nonlinear Jacobian FD
and directLU/GMRES parity pass3tests/.375s. GMRES solves each CURRENT Newton
matrix with an explicitly reused LU preconditioner; no frozen-Jacobian
substitution or silent solver fallback. Current helper snapshots and all failed
outputs retained. This is an experimental compatible-layout control, not a
proved pressure-stable method.

Same3840queries/physical parameters: coarse directGMLS versusFEM phi1.1626%,
terminalphi1.1371%,terminalminorityq3.3005%,u.8051%,p6.4481%,terminalcontour
1.8572%R0. Completed onlinePINO20k versusFEM phi5.3235%,terminal7.8813%,
terminalminorityq22.4164%,u2.3826%,p9.9022%,contour11.3996%R0; versusdirect
coarsephi4.9287%,terminal7.1248%,contour10.1196%R0. This suggests FEM/nonlocal
differences are not the entire phase-shape gap, but coarse reference boundary
flow/pressure and spatial/time error remain unvalidated. It does not separate
PINO AD/SBP/GMLS discretization from network error exactly.

One production192x80/.025 CPU solve is live in independent screen840158,
solver840159. The waiting launcher only was ended after verifying independent
sessions; same solver remained alive under screenPPID1, no solve restart.
A finite detached validation helper waits for that actualPID, performs exactly
one192x80/.0125 CPU trajectory, then spatial/time and three-way field
comparisons. Explicit limitsphi/terminalphi/u2.5%,p8%,maximum sectionflux
2.5%ofdrivingQ. Failed gates remain explicit; no retries/new FEM/training or
old automatic goal/queues. No default/reference promotion before gates.
Relation: channel-derivative-clarification.

## 2026-11-01 — User authorizes GMLS-first PINO residual control

User requests stopping current training and trying GMLS in PINO, then explicitly
confirms trying GMLS derivatives. Process inspection shows previous20ktraining
and finite audits already completed; GPU empty, only separately authorized CPU
reference/refinement jobs remain. Retain those for this comparison. No training
process was falsely reported killed. Clarified GMLS is a finite-neighborhood
reconstruction of local differential functionals, not a different nonlocal
physical PDE or the regional pair-integral kernel. Source: Compadre GMLS overview
https://github.com/sandialabs/compadre#generalized-moving-least-squares-gmls .

Cold20k matched width128 online/SOAP/FP32 control: retain exact model, stream
function physical lifting, IC/BC targets, timeBDF2, quadrature, sampler and seed
provenance. New opt-in derivatives.kind=gmls_first replaces PDE/BC first jets
with checked GMLS stencils; phase_transport.kind=gmls_conservative uses GMLS
div(phi*v), retaining original SBP physical loss measure only. Existing GMLS
Laplacian stays byte-identical. Velocity is still the SAME analytic AD curl of
the network streamfunction, preserving exact physical divergence/no-slip/flux;
this is residual-derivative isolation, not an all-spatial-AD-free architecture.
No redundant approximate continuity loss is added; GMLSdiv is diagnostic only.
This control cannot by itself exclude every nonlocal truncation error or exactly
match a discrete primitive-variable reference. Report all three error sources.

Construct domain/boundary gradients on CPU outside parameter AD. Validate each
actual geometry's rank/reproduction, shapes and integer indices. Old802drawscreen
only certifies the unchanged Laplacian/prior, not the new boundary gradients;
record that scope and actual gradient checks explicitly. Preserve old checkpoint
arithmetic and default configs. No Git/default/SOTA promotion or FEM queue.
Relation: channel-derivative-clarification.

## 2026-11-01 — GMLS residual PINO preflight passes and finite control launched

Five new tests plus five focused regressions pass. Tests include independent
cubic boundary gradients, conservative-form flux signs, loss parameter FD,
unchanged physical output/initialLaplacian, invalid config/schema rejection and
actual canonical3updateonline/SOAP/rolling/final-input audit. Shape guard recheck
passes.818boundarytemplate constructions (16initial+802online/prefetch) pass in
20.494s: maxcondition1.92978e6, polynomialerror2.3918e-13. Identical domain
QRgeometry/basis/neighbors inherit the old finite-prior rank screen, while every
actual domain-gradient construction also validates its own functional targets.
No PDE/FEM/NN solve enters input preparation.

New durable screen858940.channel_gmls_first_online_20261101 owns runner858941/
train858968, run20261101-5090-gmls-first-online-width128-01. Canonicaltrain.py cold20k
with finite saved-run audits, no retries/newtrainingqueue. All16shared initial
input arrays match original baseline exactly, all21keypayload shapes/dtypes/
ranges pass, model and completeSOAPinitial bytes exactly match. Separate eval
payload and17reservedgeometries checked;14numericalsource snapshots match.
Actual first optimizer update and rolling refresh are still pending initial
compilation at this record; no trained accuracy/speed improvement claimed.

The user was told no old training process existed to stop: original20k had
already finished. Retain separately authorized CPU numerical-reference jobs,
which use no GPU/FEM. New residual derivative/flux settings are opt-in; no
physical ansatz/default/SOTA, checkpointcompatibility or Git history change.
Current-stage aliases now refer to the newGMLSrun; chronological
online_rolling_launch_20261101 explicitly retains the completed original case.
Relation: channel-derivative-clarification.

## 2026-11-01 — GMLS residual control enters real GPU updates

Supersede the preceding launch-stage pending/compilation label: the actual
journal had already reached500 while the launch memory was being written.
Independent live-prefix audit now verifies1200loggedupdates,23FIFOrefreshes/
46actualnewinputs, stateless geometry parameters and both domain/boundary
gradient rank/reproduction guards, with no inputPDE/FEM solves. InitialGPU
physical monitor agrees with original within3.524e-9, in addition to exact
coldmodel/SOAPbytes and all16sharedinput arrays.

Nominal1000phi/terminalphi/u/p=10.2882/13.4019/5.9343/38.1254%; early results
not final accuracy/superiority/generalization evidence. Effective500--1000
interval.094917s/update includes monitor/input/host overhead, not isolated
operator timing. Keep same20kbudget/finalaudits. Newcurrent aliases refer to
the GMLScontrol; chronological original20krecord remains intact.
Relation: channel-derivative-clarification.

## 2026-11-01 — Scope of PINO versus direct-GMLS alignment clarified

User asks whether the current PINO derivatives match the direct GMLS reference.
Source inspection confirms the same degree3/k36/weight16 reconstruction family,
full-node scalar/velocity Laplacian and conservative-form CH transport, but not
the same complete discrete system. Direct pressure gradients reconstruct from
interior pressure nodes to full velocity nodes; PINO differentiates pressure
values on the full node cloud. PINO retains AD streamfunction velocity and exact
continuous incompressibility; direct solver uses primitive velocities with a
GMLS continuity equation. Natural BCs use off-node soft losses in PINO versus
strong equations at tensor-edge nodes in the direct solve. BDF2 parameters match,
but PINO histories come from the current global network, direct histories from
previous solved states. The completed displayed reference is96x40, while PINO
uses192x80; the separately launched fine reference is a distinct control.

Call this residual-derivative alignment, not identical discretization. Reject
attributing the entire remaining discrepancy solely to neural training. This
clarification changes no live job, numerical setting, default or artifact result.
Relation: channel-derivative-clarification.

## 2026-11-01 — Matched GMLS PINO interim8000 status

User asks for results. Actual metrics.jsonl records at the identical8000updates
and same dense localFEM queries: GMLS/original phi6.2072/6.4706%, terminalphi
8.5074/8.9114%, u4.2926/3.4888%, p12.0856/11.1892%. Modest phase improvement
does not establish overall superiority; velocity/pressure currently worse.
5000--8000 elapsed monitor intervals give.093407/.174751s/update,1.87085x ratio.
This includes evaluation/online/host overhead and excludes initial compilation;
it is not isolated derivative timing. Keep prescribed20k and final shape audits,
not selecting a checkpoint or promoting defaults from this intermediate result.

Actual CPU fine reference at158/240steps,t3.95/6; validator still waits for fine,
half-dt has not started. Current PINO errors still reference existing localFEM,
not an unfinished GMLS trajectory. Input audit scope remains through1200logged
updates; later scalar logs are not a new complete input audit. No run mutation,
Git/deletion/new training/FEM, or automaticgoal restoration.
Relation: channel-derivative-clarification.

## 2026-11-01 — Actual10k gallery and bounded streamfunction audit

Requested latest fields replay completed on CPU for ckpt_010000.eqx; actual
same-query localFEM phi/terminalphi/u/p=6.059923/8.554646/3.822430/10.484431%.
Maximum logged-metric gap2.407e-8; exact reference points/times/fields checked.
Phi/speed galleries at0/1.5/3/4.5/6, pressure at.5/1.5/3/4.5/6, and equal-scale
zero-contour zoom inspected. Late prediction remains wider/flatter. Terminal
minorityq24.6198%, contour12.8044%R0; no shape-resolution success claimed.

User asks whether streamfunction AD velocity is responsible. Audit the saved
checkpoint without changing training: compare actual AD curl against independent
finite differences and pointwise reverse AD; check continuous AD divergence
separately from GMLS discrete divergence and conservative-flux product defects.
Also diagnose GMLS curl commutator; replacing AD curl by arbitrary GMLS curl
does not automatically guarantee discrete incompressibility. CPU FP64 promotion
of saved FP32 coefficients is only a rounding diagnostic, not a new training
result. No new solve/training, optimizer/BC/loss/default change or Git action.
Relation: channel-derivative-clarification.

## 2026-11-01 — Saved10k streamfunction derivative audit completed

Actual CPU audit uses92mixed global/interface querypoints and.5/1.5/3/4.5/6s.
FP32 actual JVP curl versus pointwise reverseAD max8.941e-8; querybatch change
max2.384e-7; continuousADdiv max5.215e-8. CenteredFD h.01/.003/.001/.0003 has
relative gaps2.428e-4/1.979e-5/2.638e-5/9.798e-5, showing FP32 roundoff at
small h. Promote saved coefficients/inputs toFP64 only for diagnosis: reverseAD
gap2.359e-16, div1.422e-16, FD relative errors2.217e-6/1.994e-7/2.215e-8/1.994e-9
at h.001/.0003/.0001/.00003 (quadratic convergence). Promoted64 versus actual32
velocityrelative1.008e-7. No AD sign/axis/batch-coupling bug observed on probes.

Full15633node compatibility uses savedFP32 fields/weights with FP64 accumulation
for diagnostic reduction, not bitwise replay of FP32 residual arithmetic. At6s
GMLSdiv interiorRMS1.281e-4/interface6.496e-6. Interface phi*div RMS versus
ADadvectiveRMS=2.051e-6, conservativeGMLS minusADtransport ratio.001332;
early.5s corresponding ratios.0001375/.01417. Thus no large interface divergence
anomaly was found; this does not exclude accumulated discretization or prove a
unique cause of phase deformation. GMLS curl also has nonzero discrete divergence.
AD correctness does not establish physical accuracy of the learned streamfunction
or equal optimization behavior versus primitive velocity. No new ablation started.
Relation: channel-derivative-clarification.

## 2026-11-01 — User clarifies GMLS curl replacement, not an AD bug hypothesis

Clarified requested concept: replace psi-to-velocity differentiation itself,
u=Dy*psi,v=-Dx*psi, with precomputed GMLS matrices. Existing GMLS-first trial
does not do this; physical curl remains AD. Saved10k audit already computes a
GMLS curl as postprocessing, not as a newly trained model. With the same gradient
pair, its discrete divergence is (Dx*Dy-Dy*Dx)*psi; generic irregular-cloud
reconstruction has no exact commutation identity. The measured terminal interior
GMLS-curl divergenceRMS8.731e-5 confirms a nonzero defect on this checkpoint.
Smooth streamfunction wall/inlet lifting likewise does not by itself give exact
finite-stencil boundary velocities. A future replacement must explicitly handle
discrete continuity and velocity BCs or use compatible operators; parameter
backpropagation remains AD even when all spatial derivatives use stencils.
No new training, numerical implementation, runtime or default change is implied
by the feasibility explanation; current finite jobs remain as previously launched.
Relation: channel-derivative-clarification.

## 2026-11-01 — User requests reference versus PDE/BC convergence diagnosis

Scope: investigate a shared reference boundary error versus PINO optimization;
do not infer validity merely from FEM/GMLS agreement or small stochastic loss.
Completed fine192x80 GMLS versus existing localFEM: phi.2910%, terminalphi.2668%,
terminalminorityq.7694%, u.1039%, p.5625%, contour.4220%R0. Independent halfdt
GMLS validation is still running. GMLS-first PINO20k is now trained, final
phi4.9331%,terminal7.1679%,u2.7692%,p9.9643%; finite audits are completing.

Plan: source/weak-form/normal/tag/pressure-traction audit; full240time-node frozen
PINO PDE/BC evaluation, including original versus independent boundary sites
and physicalAD checks; compare nominal and a final-pool training geometry.
For causal evidence, freeze learned velocity and reintegrate only CH from the
same analyticIC, first with target BCs then with actual learned natural-BC data.
Begin96x40/dt.025 (same existing coarseGMLS resolution) as an explicitly bounded
diagnostic; use its two runs to separate phase-equation defect from BC defect,
not to claim an exact full coupled-reference error. Validate CH Jacobian and
equilibrium before use. No new trained model/default/PDE/BC change. Keep native
CPU halfdt solver; never overlap FEniCS with JAX GPU. Frozen feature preparation
may be cached only inside this read-only checkpoint diagnostic.
Relation: channel-derivative-clarification.

## 2026-11-01 — Boundary blind spot found; causal velocity controls required

Actual frozen240-node nominal audit reproduces canonical FP32 loss within3.18e-8;
feature-chain physical replay9.54e-7. Sampled objective is99.27%PDE, but this is
misleading for unsampled BCs: wallmu_n RMS original sites.00562, independent192
sites/side GMLS.6834 and continuousAD.5690. A separate512sites/side trace shows
the large defect is localized near outlet corners, after the last48midpoint
wall sample, not broad wall oscillation. At6s original-site AD/GMLSmu_n RMS
.03448/.00976 versus denseAD/GMLS.51468/.67567. Fixed boundary coordinates
across all geometries leave this corner blind spot despite geometry rolling.
Do not attribute all droplet error to it before sensitivity checks.

Target-zero-BC CH reintegration with frozen PINO velocity still has terminalphi
6.4859%, versus PINO7.1679%; phase defect alone is not a complete explanation.
Add same96x40CH controls driven by fineGMLS reference velocities, independently
linear/PCHIP interpolation from13stored times. This interpolation is an explicit
diagnostic uncertainty, not a new reference; compare both before attribution.

Actual FEM nonzero Neumann/traction MMS passes. Read-only native snapshot hook
added, short callback/no-hook parity and full original64x24/.025 trajectory
reproduction are exactly0. Native FEM derivative/traction traces are not zero
pointwise (weak natural enforcement); report them without treating raw traces
as equivalent to weak residuals. DirectGMLS fine BC/interior continuity gaps
~1e-11--1e-14; coarse max sectionflux error27.12%drivingQ is a real failed
compatibility control, reduced to.08666%onfine. Fine time refinement pending.
No altered physical BC/NN/default/training. Relation: channel-derivative-clarification.


## 2026-11-01 — Controlled diagnosis favors coupled flow convergence; BC blindspot is separate

All bounded diagnosis jobs completed. Exact phase reintegration under learned
velocity yields terminalphi6.48589%(zeroBC)vs6.48591%(learnedBC), solutiongap
.002635%. Changing only velocity source to fine reference gives.92977--.97533%
(PCHIP/linear13snapshot interpolation), with all nonlinear residuals<5.5e-13.
This favors velocity/coupledPDE accuracy as the main droplet-shape bottleneck;
not merely phase-Neumann failure or a shared reference implementation bug.
Reference interpolated-velocity and96grid limits are retained explicitly.

WholevelocityL2=2.77%conceals droplet-centeredvelocity127.4%andstrain88.9%errors;
interface35.4%/25.3%. Common-query reference-strain difference5.93%/2.13%is much
smaller thanPINO87.9%/25.4%. Full240time nominal and one actualtrainingpool0
residuals are similar, and chemical relation is their largest scaledPDE term.
Actual independent-canonical loss gap3.18e-8/7.67e-9 validates audit arithmetic.

A genuine boundary sampling blindspot remains: densewallmu_nRMS.68GMLS/.57AD
versus.0056atfixedtraining sites;97--98%oflatewallmu_nenergy is nearoutletx>3.95.
Fix this coverage/validation independently, not claim sampledBCloss proves BCs.
Fine homogeneous steadyStokes response to learned outlettraction is tiny in the
droplet (velocity7.9e-7); calibration and source signs pass. This static result
is not a proof excluding all transient/nonlinear boundary feedback.

Nonzero manufactured FEM Neumann/traction checks, exact nativeFEMreference replay,
and nativefineGMLS BC checks find no shared boundary implementation error.
CoarseGMLS27.12%flux FAIL remains unaccepted, fine.08666%Q. FineGMLS halfdt CPU
trajectory remains the only running continuation; do not promote reference yet.
Optional read-only FEM snapshot hook changes no field (actual parity0), docs
updated. No new training/default/SOTA/Git/cleanup or automaticgoal action.
Relation: channel-derivative-clarification.


## 2026-11-01 — Continue coupled optimization with independent BC quadrature

User authorizes the next optimization after diagnosis. Use positive standard
192-point Gauss-Legendre quadrature on each physical boundary side for the
explicit BC losses; preserve the original48-midpoint encoder stream in separate
known-input arrays, so this changes enforcement coverage without changing the
conditioning map. Arc-length Jacobians multiply quadrature weights, no corner
vertex or arbitrary normal selection. This repairs the observed fixed-site
blindspot; it is not assumed to solve the main droplet deformation error.

Compare fresh20k uniform and existing stopped inverse-L1-gradient-norm weighting
controls with identical initial model/SOAP and online inputs. Reuse explicit
repo settings (epsilon1e-6,cap1000,EMA new fraction.9,every100), separate phase,
chemical,momentum,boundary groups. This is inverse-gradient weighting, not the
original learned GradNorm objective. No phase-region masks, motion priors,
reference supervision, stagger primal changes, new PDE/BC or default promotion.
Reject online continuation rather than silently reset/import partial state.

Independent GMLS halfdt validation has finished: original explicit space/time/
flux gates PASS. Time phi/terminal/u/p=.13669/.21204/.03765/.40624%; finite fine
flux .08666%Q. Retain coarse27.12%Q failure and explicit pressure8%spatial gate;
passing finite gates is not an exact continuum certificate. No more solves.
Relation: channel-derivative-clarification.


## 2026-11-01 — Dense-BC and inverse-gradient controls finish without accuracy gain

Keep the original GMLS20k run as the accuracy comparison baseline; do not promote
either new control or change defaults. Exact coldmodel/fullSOAP and all20000
actual condition/time arrays match, with40000conditions/80000times perarm.
All per-run canonical and six independent final diagnostic stages complete0.
Nominal localFEM phi/terminal/u/p: original4.933/7.168/2.769/9.964%, denseBC
uniform5.006/7.374/4.744/12.024%, denseBC adaptive25.095/26.691/5.044/29.710%.
Terminal minorityphase and shape also fail to improve; adaptive loses its zero
contour. These are one-initialization/reused-development results, not a universal
method or SOAP ranking.

Independent512side t6wallmu-normal RMS drops from.675666 to.00819243(GMLS)
and.514678 to.0371735(AD) with denseBC, while phase/strain accuracy stays similar.
Thus BC sampling blindspot is repaired numerically but was not the main shape
bottleneck in these controls. Reject sampledBCloss as a sufficient accuracy test.

Adaptive full240node audit finds mean scaledCH MSE5.23727 versusuniform.0002013;
99.994%ofits CH residual energy is at the first positive BDF time.025. Direct
unchanged canonical loss replay confirms that node:1256.8712 versusuniform
.00914345; actual training sampled that interval334times. Similar defect appears
on an actual finaltrainingpool input. This is a real unoptimized initial-time
layer, not omitted sampling or a frozen-evaluator artifact. Positive-time
sampled losses can look small while the trajectory and late droplet are wrong.
Weights are a plausible contributor, not a uniquely proven optimization cause;
retain the deferred SOAP repeatability issue without reopening it here.

No next run is queued by the status request. Further optimization should first
examine initial-time PDE convergence/temporal sampling variance, retaining one
global network and explicit unbiased quadrature if mandatory nodes are tested.
Do not silently add timewindows, constant open-domain mass, future-motion priors,
reference supervision or a new BC. Relation: channel-derivative-clarification.

## 2026-11-01 — Increase channel temporal coverage before testing causal loss

User requests 30--50 random times per update; select40, which divides the240
positive BDF nodes into40equal strata of6nodes. Uniform sampling within each
stratum retains the original full-time mean objective in expectation. It raises
first-node inclusion from1/60to1/6, but does not guarantee that particular node
in every update. No extra mandatory node or changed time quadrature is hidden.

Preserve the best original GMLS physical model, boundary rule, width128, SOAP,
online geometry protocol and random initialization. Add an explicit40-time
research preset. The existing4-time runs remain historical comparisons, not
causal controls. Channel currently has no causal implementation enabled; the
shared CausalWeightor can supply stopped exponential prefix weights, as in
Wang/Sankaran/Perdikaris, https://arxiv.org/html/2203.07404v1 (section3).
That mechanism is relevant to the failed adaptive arm's initial-time layer,
not a proven explanation or cure for every baseline shape error.

Use explicit8-time gradient accumulation to bound memory: all40times and both
conditions use the same current parameters, averaged before one gradient clip
and one SOAP update. This is an execution strategy for the same loss, not time
windows or five optimizer updates. Independently verify full40-time loss and
parameter-gradient identity, then measure real production-grid speed/memory.
First run a finite5000-update noncausal40-time control to isolate time coverage;
causal requires a separate matched40-time experiment, not a comparison against
the old4-time trajectory. No default/SOTA promotion or FEM solve. Relation:
channel-derivative-clarification.

## 2026-11-01 — Check unchunked40-time memory without interrupting training

User asks whether gradient accumulation is necessary and whether all40times
can fit32GB in one call. Accumulation is an execution choice, not a PDE or
optimizer requirement; the measured9.65GiB is for8-time blocks and cannot
establish the unchunked peak. Keep the ongoing cold5k control unchanged.

Compile, but do not execute, the unchunked full loss+gradient+SOAP update with
the exact128width/B2/192x80/FP32 model. Compare8and40time compiler memory plans;
model/state/data remain on host, GPU preallocation is disabled in the separate
diagnostic process and GPU autotuning is disabled to avoid profiling kernels
alongside the live training. These diagnostic flags are not applied to training.
Use JAX compiled.memory_analysis temporary+argument+output-alias bytes. This
is a compiler estimate with a different tuning setting, not a measured runtime
peak, speed benchmark or authorization to replace/restart the current run.
If fit is uncertain, retain the uncertainty rather than force an OOM test on
the occupied card. No new numerical method/reference/accuracy control or Git
operation. Relation: channel-derivative-clarification.


## 2026-11-01 — Retain current8-time accumulation after unchunked memory planning

The completed full40 compiler plan exceeds physical32GBcard capacity. Retain
8-time accumulation in the live40-time control; do not interrupt it or trigger
an occupied-card OOM test. Treat disabled-autotuning compiled-buffer totals as
scoped estimates, not measured runtime peaks or a proof against every possible
optimized implementation. Exact plans/verification belong in the active task
and channel-unchunked-memory-validation.json, not a new default or accuracy
claim. Relation: channel-derivative-clarification.

## 2026-11-01 — Matched40-time causal control after the completed uniform5k

User explicitly requests continued optimization. The40-time uniform5k run and
all finite replay/input/shape/full240node audits have completed; preserve it as
the matched control. Test one cold5000-update causal run, with the same model,
fullSOAP initialization, physics, geometry draw stream,40time strata and8-time
memory blocks. No restart/continuation, reference labels, new BC, region mask,
motion prior, GradNorm or default promotion.

Define per-condition/per-time loss as the sum of the existing nine spatially
normalized squared PDE/softBC terms. Shared CausalWeightor.compute_weights
supplies stopped exp(-epsilon*prefix_loss). Apply the same temporal weight to
all nine terms; hardIC and exactflow constraints stay unchanged. Compute prefixes
over ALL40times, independently for each geometry, before accumulating weighted
gradients over8-time blocks. A no-gradient forward pass stores only40x9loss
values, then a second blockwise pass differentiates with frozen global weights.
Clip and update SOAP once after the complete mean gradient.

Use the published increasing epsilon sequence(.01,.1,1,10,100), fixed1000updates
per stage for this finite pilot, not the paper's weight-triggered early exit.
Source: https://arxiv.org/html/2203.07404v1 section3/Algorithm1. This is sampled
causal weighting, not a full240time-prefix certificate; the firstBDFnode is
sampled with1/6probability per update. Log unweighted parts and all weights/
segments, audit the complete unweighted240node residual after training. Compare
physicalL2, minorityphase and contours, not just the discounted objective.
Preserve noncausal arithmetic/step and validate zero-epsilon full-loss/gradient
identity plus independent frozen-weight gradients and cross-block prefixes.
Relation: channel-derivative-clarification.

## 2026-11-02 — Reject promotion of the fixed-stage causal40 pilot

Preserve uniform40 as the better matched5000update control. The fixed1000step
causal schedule regresses sharply after epsilon10->100: late temporalweights
collapse to zero, unweightedphase residual rises while weightedloss stays small.
Training and canonical replay/input/hardflow/global-prefix checks complete;
existing finiteowner must finish its shape/fulltime/paired-draw audits. Do not
restart a completed run or queue a new experiment from this status request.

Reject a small discountedobjective as sufficient convergence evidence and do
not infer a general failure of causal weighting or a uniquely identified SOAP
bug. Before any further causal experiment, assess residual/weight-convergence
gates for strength advancement rather than a forced wall-clock stage switch.
This is a future candidate, not an implemented guarantee. Preserve the physical
PDE/BC/representation/defaults and all failed outputs. Relation:
channel-derivative-clarification. Results and exactresume stay in the active task.

## 2026-11-02 — Reuse existing causal weight feedback for the channel pilot

User explicitly requires adaptive causal strength and points to existing
examples. Reuse shared CausalWeightor.update_eps, already wired in melting,
corrosion and electropolish; do not invent a new physical residual or patch the
fixed-stage outcome. Its rule increases strength when the last sampled-time
weight exceeds max_last_weight and decreases it when mean weight falls below
min_mean_weight. Preserve the old fixed-stage config/results for provenance.

Add an explicit adaptive config: eps_init1,step_size1.1,max_eps100,
max_last_weight.99,min_mean_weight.5. These are transparent engineering settings,
not a physical law or established optimum: .5 is the existing melting/corrosion
backoff threshold; 1.1 is the existing electropolish-operator multiplier. In
particular the per-time mean is at least1/Nt because w0=1, so a threshold below
that floor cannot activate backoff. Do not inherit .01 blindly for Nt40.

One scalar strength is shared across the condition batch. Apply the existing
controller independently to each geometry and take the minimum proposal: any
underweighted sample relaxes the common strength, and an increase requires all
samples to pass. The nine existing PDE/BC terms retain common global40time
prefixes; eight-time memory blocks/oneclip/SOAP and all physical settings remain.
Record used/next strength and pergeometry mean/last weights at EVERY update,
then independently replay the whole feedback chain and periodic full prefixes.
Validate increase, hold, backoff, disagreement, cap and tamper detection plus
actual canonical training before one matched cold5000run. No reference solve,
default promotion, Git action, automaticgoal or subsequent queue.

The previous fixed-stage owner stopped at its fulltime numerical cross-check
(gap9.590e-6 above its unchanged absolute gate), after training/replay/input/
phase/shape/gallery completed. Preserve this failed audit; do not loosen the
gate or claim all finalaudits passed. Its remaining completepaired input/metric
check can be run separately on CPU; no training/reference retry. Relation:
channel-derivative-clarification.

## 2026-11-02 — Show saved channel fields after the current finite endpoint

User asks to see physicalfields from the current adaptivecausal experiment.
No intermediate model/field is stored: only the prescribed5000checkpoint exists
at the endpoint. Preserve live training and wait for its already-authorized
finite endpoint rather than fabricate a partialfield or interrupt/restart it.
Prepare a CPU-only saved-array gallery at exactsaved times0,1.5,3,4.5,6. Use
existing plot_fields for phi/speed/pressure reference-prediction-absoluteerror,
and existing rawmapped zero-contour extraction to compare uniform/adaptive/FEM
with a common physicalzoom scale. No numericalinterpolation in time, solver,
networkevaluation or trainingloss modification. Spatiallinear interpolation is
for display only; metrics/provenance use exactoriginal savedqueries. Check
samebudget/reference/points/times/geometry and independently reproduce stored
L2 before drawing. Media stay external, regeneration helper and smallreceipt
stay in Git. No defaultpromotion, newrun/FEM, Git/history or cleanup action.
Relation: channel-derivative-clarification.

## 2026-11-02 — Matched time-JVP and continuous-resampling control

User questions time-difference error and explicitly requests timeJVP with fresh
random times eachupdate. Clarified that40 sampled times are drawn from240BDF
nodes and do not define dt: BDF2 always uses.025 including neighboringstates.
Time-discretization bias remains testable, not an established cause of phase
error. Preserve the runningadaptiveBDF5000 endpoint/gallery and finiteaudits.

Add one explicit time_derivative={kind:jvp,sampling:continuous_stratified}
research preset inheriting the SAME adaptivecausal40 recipe and removing BDF2.
Forty orderedcontinuous times are freshly sampled eachupdate, shared across
conditions; geometry/space/GMLS/model/IC/BC/SOAP/seed/8timeblocks remain fixed.
TimeJVP differentiates canonical physicalfields, including ADcurl velocity;
spatial PDE/BCfirstderivatives and Laplacians stay GMLS. Avoid computing unused
spatialADHessians through the old combinedfield_jets branch. Preserve the
existingBDF and legacyAD branches' arithmetic and savedcheckpoint behavior.

Test physical/timeJVP against an independent timeJacobian/finite differences,
parametergradients, sharedtimegradientaccumulation and actualcanonical online
training/resampling/causalstate replay. Before a new finitecold5000run check
productionGPUmemory/time with boundedprobe when existingGPUaudits finish. No
concurrentGPUexperiment/FEM, no reference solve/default/Git/cleanup or further
queue. Compare actualcoldstate and entiregeometry streams; timesschema changes
intentionally, so audit its global-key replay independently instead of claiming
same-time arrays. PhysicalL2 uses the SAME reference/queries/savedtimes. Both
sampling and timeoperator change as explicitly requested; do not uniquely
attribute any gain to one of them.

BDF-specific fulltimeaudit must not be applied to the JVP configuration. Give
continuous-time diagnostics an explicit path/name/scope and retain existing
old numericalgates unchanged. This is a temporal-derivative control, not a new
physicalmodel or removal of Neumann/flow constraints. Relation:
channel-derivative-clarification; requestedphysicalfield gallery stays pending.

## 2026-11-02 — User enables the continuous droplet-shape optimization goal

User explicitly enables active goal: 请按照这样的思路持续解决优化，解决液滴形状与参考解不匹配的问题.
get_goal confirms active status with no explicit tokenbudget. This supersedes
prior statements that no threadgoal exists; it does not revive any old daemon,
experiment queue or FEM schedule. Continue evidence-driven finitecontrols under
this goal, beginning with the requested matchedtimeJVP/continuousresampling.
Track localizedminority/contour metrics and actual field shape as well as global
phi/velocity/pressure; allglobal errors below10% alone do not solve the shape
mismatch. Preserve failed controls/referencegates and numericalmethod provenance.
Keep the goal active until meaningful shapeagreement is achieved; no default,
Git/history or cleanup operation is authorized by this goal. Relation:
channel-derivative-clarification.

## 2026-11-02 — Retain timeJVP control after frozen early-rate diagnostics

Read-only savedBDFnetwork probes show initialtime derivative discrepancy that
shrinks strongly under smallersteps; independentCPUprimal replay passes. Keep
the requested exacttimeJVP/continuous-sampling control running. Reject the
inference that this proves the FEMreference is wrong, or guarantees a better
trainedphasefield. InitialBE versuslaterBDF2 order and FP32/frozen-network
scope are explicit; detailednumbers live in active task/receipt.

A separate freestream/GMLSdiv probe finds a tiny lateinterface correction
relative to the CHdefect. Do not change phaseadvection on that weak explanation
now. Preserve currentoperator/BC/model while testing time; broadenconditioning
work only after inspecting the requested fixedendpoint and localizedshape
metrics. Threadgoal staysactive; no newparallelrun/default/Git/cleanup action.
Relation: channel-derivative-clarification.

## 2026-11-02 — Check the streamfunction inlet envelope after matched time-JVP

The requested cold5000timeJVP/continuous-time control has completed training
and canonical replay: phase/terminal/velocity/pressure6.77595/9.00161/4.36082/
8.20213%, with nearly coincident late contours against adaptiveBDF. Do not
attribute the remaining flattening to the BDF timestep. Final finite residual/
shape audits are still owned by the existing runner and must finish unchanged.

Under the user active droplet-shape goal, next test one generic hard-boundary
ansatz normalization, after the current GPU owner exits. Current streamfunction
correction contains (x/L)^2 even when phase lifting is normalized. At x=.8,L=4
this suppresses its amplitude by.04. A saved-field decomposition shows late
interface velocity correction is small and underfit despite modest global
velocity L2; this motivates a conditioning control, not a proved unique cause.

Add opt-in stream_lifting={kind:normalized_inlet}, using the EXISTING inlet
length scale: h(x)=(1-exp(-x/ell))^2 instead of (x/L)^2. Both h(0)=h'(0)=0;
wall factor16eta^2(1-eta)^2 and its gradient vanish at both curved walls.
Thus full inlet velocity, wall no-slip, exact section flux, initial zero
velocity and physical curl incompressibility are retained. No evolved droplet
prior, regional weighting, PDE/BC/reference change or new length is introduced.
Absence must retain original arithmetic and old checkpoints. Positive-time
initial physical velocities intentionally change under this ansatz, while raw
cold network/SOAP and t0velocity are unchanged; do not claim all initialfields
are equal. Keep JVP/fresh40times/adaptivecausal/all other settings fixed.

Validate hard constraints/flux/divergence with independent FP64 derivatives and
parameter-gradient finite differences, strict configuration/oldbranch parity,
then bounded production-gradient resource probe before one matched cold5k.
Comparison must require the completed JVP baseline, exact actualtimes/conditions/
initial-final inputs, coldrawmodel/fullSOAP and same saved physical queries.
No overlap with current GPU audits, FEM/default/Git/history/cleanup action, or
automatic later experiment queue. Relation: channel-derivative-clarification.

## 2026-11-02 — Diagnose inlet-envelope derivative stiffness without changing the live run

The normalizedstream trial is worse at500steps (phase41.55%,velocity40.23%)
than its matchedJVP baseline (10.33%,6.85%); retain the prescribed5000endpoint.
Do not promote or restart on this earlycomparison. A generic hard-boundary
factor can increase PDE stiffness even while improving its value scaling.

For h=(1-exp(-x/ell))^2, its thirdderivative at0 is -6/ell^3: existingphaseinlet
ell=.05 gives -48000, while the originalquadratic has zero thirdderivative.
Viscosity of curlpsi involves THIRD derivatives ofpsi; this can amplify a narrow
lifting boundarylayer and GMLS truncationerror. Check independently with a
read-only frozen COLDmodel/actualgrid probe, not another training run.

Compare originalquadratic, actualnarrow gate and one geometry-scale diagnostic
h=(1-exp(-x/H))^2 usingexistingchannelheightH. This is only a frozen diagnostic;
no newruntimeoption, hyperparameter, PDE/BC/reference or live-source change.
Use exact savedFP32parameter/operator values promotedtoCPUFP64 for derivative
identities and canonicalprimal/rate parity. Measure fullgrid scaledresiduals,
inlet allocation and approximateGMLSdivergence. No evolvedlabels, no FEM/GPU
experiment overlap. Only a verified evidence-based laterdecision may authorize
another finitecontrol. The first decisionappend failed on a Python quoting
error; corrected immediately, with no productionnumerical changes. Relation:
channel-derivative-clarification.

## 2026-11-02 — Restore the short dashboard role without discarding evidence

PROGRESS grew to1244lines of duplicated completed-task results and superseded
live-owner statements, conflicting with its required short-dashboard role.
Preserve the entire prior dashboard in a dated historical snapshot, rebase
relative links and verify every destination is unchanged. Replace only the
current dashboard with the one unchanged active task/goal, exact currentowner,
failed/passing comparison scope, linked receipts and a small recent-task index.
The full active task, numerical evidence, failed gates, decisions and external
runs remain intact. This is memory maintenance during the verified live wait,
not a scope reduction, active-task switch, completion claim or Git operation.

## 2026-11-02 — Inspect original JVP phase/flow gradient interference read-only

The new narrow-envelope control does not explain the ORIGINAL model's flat
late droplet. While that finite run finishes unchanged, inspect the saved
originalJVP5000model: split the existing9scaled terms into phase/chemical/phaseBC
versus momentum/traction, and measure complete/shared-trunk gradient norms and
cosines on actual nominal+finalpool0 inputs and8fixed diagnostic times.
Use exactsavedFP32values promotedCPUFP64, no fitting, lossweight change or labels.
Check finitegradients and exactsum ofgroup parts. This can reveal a competing
optimization direction but cannot reconstruct SOAP's historicalupdates, prove
a unique cause, or establish that independentfield/block training will work.
Do not add a newarchitecture/trainingqueue based solely on the hypothesis.
Relation: channel-derivative-clarification.

## 2026-11-02 — Do not generalize an early-biased eight-time gradient probe

The first originalJVP probe has positive phase/flow cosine (sharedtrunk.743),
not cancellation, and flowgradient norm8.73times phase. Its eight fixedtimes
put HALF the samples in first.25s; this is NOT representative of a uniform
fullhorizon trainingbatch. Preserve that diagnostic and its limitations.

Before drawing a field-block/weighting conclusion, run one independently
stratified40-time fullhorizon frozenprobe, sameactual twoinputs/model/operator
values and no causaldiscount. Accumulate five8time gradients at one unchanged
parameterstate with explicit hostFP64 mean, preserving fixed compiledshapes.
Report the complete mean-gradient cosine and all blockdiagnostics. This is
new temporal coverage for an unresolved inference, not a repeat of an unchanged
numerical suite or a trainingupdate. Live narrowgatecontrol remains unchanged.

## 2026-11-02 — Separate frozen phase-feature capacity from a training remedy

The representative40-time originalJVP gradient probe is positive (sharedcosine
.699); do not claim persistent NS/phase gradient cancellation or introduce
independentfield/stagger architecture on that unsupported explanation.

Inspect the phase features of the unchanged saved originalJVP network by a
reference-informed LINEAR SUBSPACE PROJECTION, using its saved nominalFEM field.
Extract the128learned decoder features plusbias, multiply by the exact hardIC/
inlet gates, and solve an explicit column-scaled SVD least-squares projection.
Check exact reconstruction of the saved physicalphase first; record rank,
singular values, coefficientnorm and the attainable frozen-basis field error.
This is an unconstrained REPRESENTATION diagnostic, not a physicalsolver or a
productiontraining result. Evolvedreference rows are used in this diagnostic
only, never in training, checkpoints, initialization or lossweights. Emit no
fitted checkpoint or reusable headcoefficients. A lowprojection error does not
prove a coupled PDE solution with these frozenfeatures exists; a higherror is
not an architecture-wide lower bound because the trunk can change. Relation:
channel-derivative-clarification.

## 2026-11-02 — Reject narrow stream normalization and test one smooth geometry-scale gate

Narrow-inlet5000 and ALL finiteaudits complete, oldowner187439 EXITED. Physical
phase/terminal/velocity/pressure38.142/41.527/33.568/64.027%, zero-contour IoU0:
reject this recipe, preserve its exactstate/input/time/shape/residual evidence.
Do not relabel this failure as a speed/accuracy improvement or reference error.

Frozen originalphase-feature projection confirms its current learnedbasis has
some unused representational room (unconstrained labelprojection pooled3.364%
versus actual6.776%, headnormratio2.50); this is NOT a physics-trained result.
No fitted coefficients/checkpoint were emitted or will be imported. Full40-time
phase/flow gradientcosines are positive, so do not add a splitarchitecture or
stagger on an unsupported persistent-cancellation hypothesis.

Next ONE cold5000 control uses stream_lifting.kind=normalized_height:
h(x)=(1-exp(-x/H))^2 with existingpositivechannelheightH. This restores more
upstream stream sensitivity without the narrowgate's large thirdderivatives.
The independent frozenprobe already reproduces canonicalold/narrow outputs and
shows no inlet residual concentration for this candidate. Require newbranch
hardBC/flux/divergence/parametergradient/config tests, then boundedproduction
GPUprobe beforelaunch. All other model/GMLS/JVP/fresh40times/causal/SOAP/
geometry/IC/BC/reference settings remain those of the completed ORIGINAL JVP
control, with exactrawcold/fullSOAP and all actualtime/geometry parity.

Preserve the existing normalized_inlet and absentflag arithmetic for previous
checkpoints; both researchoptions stay explicit/off. No newlengthscale, evolved
interfaceprior, fieldlabels, PDE/BC change, newreference/default/Git/cleanup or
later experimentqueue. Original dropletshape goal remains active/unachieved.
Relation: channel-derivative-clarification.

## 2026-11-02 — Validate interior chemical static condensation before integration

The height-scale trial also has poor earlyaccuracy (1500phase39.895% versus
originalJVP7.442%). Preserve its existing5000endpoint; do not continue a family
of inlet-scale tuning. Investigate the mixed chemical variable as a general
coupling issue while this run finishes unchanged.

For the ORIGINAL discretechemical row r_mu=mu-A(phi^3-phi)+kappa*Lphi on
interiornodes I, define mu_bar_I=A(phi^3-phi)_I-kappa*(Lphi)_I and retain ALL
mu_B and independent boundary-query traces. This is algebraic elimination of
INTERIOR unknowns only. Projecting boundarymu as well would change the current
Neumann/Dirichlet closure and can overconstrain the discreteproblem; reject it.
At the nodal-equation level, zero sets are identical: every originalsolution
is fixed by this projector, and every reducedsolution satisfies r_mu_I=0.
This does not assert identical finiteNN parameterizations or improved training.

First add an UNUSED pure projector/rate-linearization prototype and verify its
idempotence, retained boundaryvalues, dense-matrix/stencil consistency, exact
manufactured GMLS gradients, and timeJVP/finite-difference chainrule. Compare
frozen originalJVP fields and independently solved directGMLS nodal reference
under the SAME currentstored operator. No trainedweights/physics/BC/default
change or reference solve. Only integrate a researchpreset after these checks
and the currentheight control's fixedendpoint provide evidence. Keep all
physical/evaluation/query semantics explicit; no rawmu reported as projectedmu.
Relation: channel-derivative-clarification.

## 2026-11-02 — Integrate exact interior chemical constraint as physics-only global refinement

Height-scale5000 and ALLfiniteaudits COMPLETE/EXITED. It also fails accuracy
(phase38.262%,terminal41.205%,velocity32.737%,pressure65.077%). Stop the inlet-
normalization family; preserve both failed controls and the originalJVP baseline.

The unused chemical projector/rate and query-recovery prototypes pass6focused
contracts (3algebraic5.601s,3physical-query102.315s). Native directGMLS interior
projection changes mu by at most2.831e-7relative; projected interiorchemical
residual1.78e-15 and independent canonicalPDE-change identity2.27e-13. On the
frozen inaccuratePINO, mu substitution worsens native muerror and CH/NS balance;
this is evidence for inconsistent coupled fields, not a postprocessing cure.

Integrate one explicit chemical_constraint={kind:interior_gmls_projection,
boundary:decoder_trace,query:mapped_bilinear}. Remove the redundant chemical
loss; keep all boundarytraces and physicalBCs. Physicalmu at querypoints comes
from the projected native field with explicit interpolation/boundarytraces,
never the unused rawinterior decoder output. Do not claim a classicalAD spatial
mu extension. Preserve all absentflag/previouscheckpoint behavior and gates.

The first trained test will be GLOBAL-TIME physics-only REFINEMENT from the
completed originaladaptiveJVP5000 model, with freshSOAP and freshrolling-pool/
step counters, lr1e-4 and5000newupdates. Rawphi/velocity/pressure should initially
match that source; physicalmu intentionally changes. This is not a coldstart,
exactonline optimizer continuation, timewindow, or a single-factor comparison
against an equally trained model. No reference-informed projection coefficients
or evolvedlabels may initialize or train it. The source checkpoint is itself
pure-physics trained and its bytes/provenance must be independently audited.

Require strictsource/config/schema, physicalparametergradients/global40-time
accumulation, actualsmall canonical training/replay/input audits, oldbranch
regressions, and bounded productionGPUresource/gradient probe before one finite
fullstage. Keep originalPDE, geometry/prior, GMLS, JVP/fresh40times, adaptivecausal
policy and BCdata. No newFEM/default/SOTA/Git/cleanup or laterqueue. Goal remains
active until realphysicalshape agreement, not a lowprojected/discountedloss.
Relation: channel-derivative-clarification.

## 2026-11-02 — Verify reduced-system integration before a production stage

Integrated interior-only chemical recovery, explicit physical query values and
model-only pure-physics initialization into canonical train/replay/diagnostics.
Eight soft terms remain; preserve boundary traces, every original physical BC,
all old absent-flag paths and unchanged numerical gates. Config/source checks
remain free of JAX imports. Parent finalmodel bytes and complete fresh SOAP
factory bytes are independently checked; new global-time counters/pool are fresh.

Full eight-term parameter gradients/finite differences and global40 versus8-time
accumulation pass; actual parent3step plus child3step canonical online training,
replay, boundary/flux/continuity, key/input/controller, model provenance and
tampered optimizer checks pass. Original timeJVP/height regressions6pass81.268s.
The initial width4 plumbing fixture failed the unchanged64point flux quadrature
measurement1.442e-4>2e-5; use an explicitly smoother spatial_scale.25 in BOTH
fixture stages instead of modifying the production bandwidth or loosening gates.
That fixture retrial passes50.964s. No production improvement is inferred.

Run one bounded20update production-grid gradient/resource probe BEFORE full
training, including alternate physical query batches/timeJVP under the same
absolute2e-5 replay gate. This specifically checks whether discrete chemical
curvature recovery magnifies FP32 query/compiler differences. Keep probe-fitted
weights ephemeral and never import them into the actual refinement stage.
No new FEM, default, cleanup or Git change. Relation: channel-derivative-clarification.

## 2026-11-02 — Retain failed FP32 physical replay gate and isolate time layout

Production chemical-refinement probe01 completed20finite gradient/controller
updates, firstcompile355.775s/warm.33449s. Ordinary querybatch replay passes
3.815e-6, but physical timeJVP primal differs2.78614e-5>unchanged2e-5. Fullprobe
FAILS; do not launch5000, relax gates, import its ephemeral fittedweights or
call it a trainedaccuracy result. Preserve actualupdates/log/failure.json and
pre-change source copies under its direct external path. Activepeak memory was
not published before this gate; do not infer it from JAX's reserved allocation.

First diagnose a FROZEN ORIGINALparent finalmodel on the actualGPU/grid/dtype:
compare ordinary13versus3-time values,3-time ordinary versus timeJVP primal,
and an explicit fixed-single-time map alternative. No optimizer or reference
labels in this diagnostic. A common fixedtime computation body may remove
shape-dependent arithmetic magnified by chemical curvature recovery; it is a
candidate, not an assumed fix. Only integrate/re-probe after actual evidence.
Relation: channel-derivative-clarification.

## 2026-11-02 — Native frozen time layout is exact; do not adopt a time map without evidence

Frozen originalparent on actualGPU/FP32/full15633nodes gives BITWISEZERO gaps
for13vs3-time native values,3-time native valuevsJVPprimal and the combined
comparison. Both existingbatched and candidate single-time-map forms are exact.
Preserve report frozen-projected-time-primal-20261102-01/validation.json and
actualsources. This disproves the proposed native time-layout explanation for
that frozen model; do not integrate a time-map workaround on this evidence.
It does not reproduce the failed full-query check after20probeupdates.

Next bounded READONLY diagnostic compares complete physical-query contexts on
that same frozen source model, ordinary versus a barrier materializing the full
native rawstate before constitutive projection. JVP/time/query branches may
otherwise compile different live channel subsets; barrier effectiveness is a
hypothesis, not an assumed numerical fix. No trainedweights/PDE/default/gate
change, optimizerupdate or evolvedlabel. Relation: channel-derivative-clarification.

## 2026-11-02 — Reject barrier workarounds; separate uniform timeJVP from causal weighting

Frozen full physical-query context reproduces the originalfailure: muJVPprimal
3.79039e-5>2e-5; phi/u/v/p gaps1.19e-7/3.73e-9/3.49e-10/7.15e-7 are small.
A rawstate barrier leaves muJVPgap unchanged; a further projectedstate barrier
worsens querybatchmu2.77042e-4 and JVPmu4.28064e-5. Allvariants exit normally as
READONLYdiagnostics and explicitly record failed numerical gates; no barrier,
time-map or changedtolerance is integrated into production. Preserve frozen
barrier01/02 reports/sources, failed productionprobe01 and all numerical gates.
No fittedprobe coefficients/weights emitted or imported. No fullchemical-stage
training started. Its FP64 contracts and finiteFP32gradient updates do not
constitute qualifiedFP32physicalreplay or trained shape improvement.

Stop this small compiler-workaround family. Leave chemical recovery an explicit
unpromoted research branch with its current numerical limitation documented.
The requested original-variable timeJVP experiment itself is complete and its
normal physical replay passes; its matched adaptiveBDF/JVP5k phase accuracy is
similar, with fasterJVP. This does not isolate causal weighting from the best
uniformBDF recipe, which has bettershape. Next meaningful goal step is a matched
UNIFORMoriginal-variable coldJVP40continuous-time control against completed
uniformBDF40, before more output/chemical parameterization changes. Keep
model/SOAP/allactualgeometry/globalkeys/IC/BC/GMLS/ref/budget unchanged, remove
only the adaptivecausal recipe by inheriting the uniform preset. Require strict
comparisonconfig/actualcoldstate/input/key proof, focusedsmall training/replay
and boundedproductionresourcecheck before one finite5000run. This is an exact
next action, not a launchedrun or an automaticlaterqueue. Goalactive; no newFEM,
default/SOTA/Git/cleanup authorization. Relation: channel-derivative-clarification.

## 2026-11-02 — Qualify and launch one uniform original-variable timeJVP control

NewuniformJVP3focusedcontracts pass54.133s (strictmatchedBDF/no causalcontrol,
full40/eightblockallparametergradient identity, actualmatched3stepcoldtraining/
physicalreplay/input/globaltimekeys/independenttimeaudit). Actualproductionconfig
matches saveduniformBDF except timeoperator/sampling/runname; versus completed
adaptiveJVP only causalweights/name differ. OriginaladaptiveJVP/BDF strictmatch
still passes. No model/loss-scale/geometry/IC/BC/operator/optimizer change.

Production20probe COMPLETE/EXIT0: firstcompile342.313s,warm.284155s,actualactive
peak8534905856bytes(7.948GiB). All20fullgradients finite, all5000plannedtime
strata/order and20actualglobal-key draws pass,11actualsourcebytecopies match.
No causalcontroller or fittedprobeweights imported. Existing reference and
finiteprior construction screen pass; sourceowner terminal, GPUcurrentlyfree,
35GiBdiskfree. This is resourcequalification, not trainedaccuracy.

Launch ONE cold5000 uniformloss JVP40/eight-time-block online geometry run using
canonicaltrain.py and finiteowner, explicituniformBDFcomparison. Keep exactcold
model/fullSOAP/allactualgeometry/continuouskey proofs and all original numeric
replay/shape/residual gates. NominalFEM developmentgeometry/onesource seed is
not a population claim. Completeallownedaudits; no newFEM/default/SOTA/Git/
cleanup, laterqueue or probeweight initialization. Goalactive untilphysical
shape agreement. Relation: channel-derivative-clarification.

## 2026-11-02 — Localize late phase error before another representation change

While the qualifieduniformJVP5000 continues unchanged, compare saved physical
phase errors in three DISJOINT diagnostic zones: current reference dropletband,
old initialfootprint outside that band, and remaining domain. This tests whether
late error is dominated by learning to cancel the additive hardIC footprint,
or by the evolving interface itself. Use physicalarea measures and verify the
zone error contributions exactly sum to totalerror. KnownIC/reference masks
are DIAGNOSTIC ONLY; no masks/labels/weights enter training. Do not change an
ansatz or residualscale based only on a plausible narrative or pooledphi L2.
The pooledminority and phi error numerators differ only by a factor1/4, so their
curves are not independent spatial-shape evidence. Contours remain necessary.
No newGPU/FEM/optimizer/default/Git/cleanup action. Relation: channel-derivative-clarification.

## 2026-11-02 — Reject residual-IC-footprint explanation; inspect chemical normalization separately

Savedfinal5000 fields from uniformBDF/adaptiveBDF/adaptiveJVP put96.90--97.16%
of terminalphase squared error in the CURRENT reference dropletband. OldIC-only
footprint contributes0.00276--0.01392%, remainingdomain2.83--3.09%. This does
not support residual initial-blob artifacts as the main observederror; do not
change the hardIC ansatz on that hypothesis. It is not an architecture-wide
capacity statement. Diagnosticmasks never entertraining.

Codeinspection also confirms loss.chemical_scale=4 controls BOTH network mu
amplitude(network.py) and chemical-row normalization(losses.py). Merely reducing
that value would change physicaloutputcoordinates and lossweights together.
Before any loss-only chemical-weight control, explicitly separate those roles
and preserve coldphysicalfields/parameters. Extend the frozenstate diagnostic
with raw constitutive-residual RMS relative to independently solved native mu,
includinginterface values, to assess whether its small normalizedloss conceals
substantial physical mismatch. No productionmodel/default/scaling change now;
currentuniformJVP5000 keeps its fixedendpoint and allowned audits. No newFEM,
GPUrun, labels or Git/cleanup. Relation: channel-derivative-clarification.

## 2026-11-02 — Uniform JVP completes with modest shape gain; isolate chemical residual scale next

UniformJVPcold5000 and ALLownedfiniteaudits COMPLETE/EXIT0, owner314769 EXITED.
Phi4.9726%,terminal6.8860%,u4.2190%,p8.8069%; warm.287328s/wall1912.18s,
activepeak8.103GiB. Terminalweightedminority19.9952%,contour10.3223%R0,
IoU80.6076%: modestgain overuniformBDF20.8196%/10.7787%R0, still visiblyflat
late. GoalNOTachieved. Cold/fullSOAP/allinitial-finalbanks and actualtime/
geometry proofs pass. Extrauniform/adaptiveJVPpair has exactcoldbytes and all
46input/drawarrayfields; configs differonlycausal/name. Do not infer a stable
multiseed ranking or populationaccuracy from this oneinitialization.

Late currentinterface(|refphi|<.9) accounts96.1--96.5%of phaseerror across
controls. Globalvelocity hides transverseerror: newterminalweightedux3.619%,
uy70.738%(referenceuyRMS.008141,errorRMS.005759). Newnativechemicalconstitutive
mismatchRMS.09934 versusreference_muRMS.18609=53.386%(interface56.251%).
Actualreference/stencil consistency remains2.831e-7relative; no newsolver.
This supports testing coupled-law convergence/physical scaling before changing
hardIC or adding geometry/region priors. It is not a proven causal explanation.

Next ONE candidate: independent chemical-row residualnormalizer1.0 while KEEPING
legacy chemicaloutputamplitude4.0, allotheroriginaluniformJVP/model/SOAP/
geometry/time/BC/reference/budget settings. A positiveexplicit optional
loss.chemical_residual_scale can override row normalization; absence must retain
old sharedchemical_scale arithmetic/checkpoints. Do NOT merelyset legacy
chemical_scale=1 (that changes both muoutputandloss). No newchemicalprojection,
fieldlabels, masks, term, timewindow or controller. This numerical loss-only
control multiplies chemicalMSE16x without changing any physicalprimal/coldstate.

Require strictsinglefieldconfig/physicalprimal+allotherloss parity, complete
parametergradient and focusedactualsmallcoldtraining/replay/input audits, then
boundedproductionresource/gradient probe before ONEcold5000 versus this completed
uniformJVP source. Keep all existing numerical gates; no defaults/SOTA/Git/
cleanup/newFEM or laterqueue. This is exactnextwork, not a launchedcandidate.
Relation: channel-derivative-clarification.

## 2026-11-02 — Separate chemical output and residual scales, preserving old physical fields

Implemented optional positiveexplicit loss.chemical_residual_scale in the row
normalizer only. Legacy chemical_scale remains outputamplitude4 and the explicit
oldrow normalizer when absent. Firstcontrol row1 increaseschemicalMSE16x, with
unchanged physicalPDE/BC/model/SOAP/time/geometry and nine softterms. Reject an
unusednormalizer when chemicalrow is eliminated. Savedsummary/continuous-time/
frozenchemicaldiagnostic metadata distinguish the two roles. Strictcomparison
permits only the newfield/runname and requires the originalsharedscale control.
No preconditionedoutput/range map, new term/mask/labels or physicalprior.

Threefocusedcontracts PASS70.769s: physicalprimal/coldparameter/allotherparts
bitwiseparity, chemicalfactor/gradientdecomposition/independentFD/global40time
accumulation, positive/unusedfields/strictconfig, actualsmallcoldtraining/
replay/fullinput/timekey/scalemetadata. ThreelegacyuniformJVP contracts also
PASS54.527s. EightAST/actualsavedsource singlefieldcomparison/gitdiff--check PASS.
No productionaccuracy claimed. BeginONEbounded20productiongradient/resource
probe from originalCOLDsource state, discard its fittedweights. Qualify before
onefinitecold5000. Preserve everyexistingnumericalgate/default/checkpoint/path;
no newFEM/Git/cleanup or laterqueue. Relation: channel-derivative-clarification.

## 2026-11-02 — Qualify one loss-only chemical-row cold5000 control

Chemicalnormalizer20productionprobe COMPLETE/EXIT0: compile339.770s,
warm.285349s,activepeak8534905344bytes(7.948GiB), all20gradients finite,
all5000plannedtime/20actualglobal-keydraws and11actualsourcebytes pass. Metadata-
only postprobe reportkey now saysactual_times_and_geometry_exact (supports
BDF/JVP comparisons honestly); no numeric/config/gradient change afterprobe.
Original4output/row1 and allother PDE/BC/model/SOAP/geometry/time settings match
completeduniformJVP; reference/construction gates pass andGPUfree.

LaunchONEfinitecold5000 through canonicaltrain.py/owner with that explicit
completeduniformJVP control. Discardprobe-fittedweights, prove actualcoldmodel/
fullSOAP/initialbank andphysicalstep0parity, followrealupdates/fixedendpoint and
allownedphysical/input/time/shape audits. Recheckuy and physicalchemicalRMS;
normalizedloss magnitudes differbyconstruction and are not accuracycomparisons.
No newFEM/default/SOTA/Git/cleanup or laterqueue; goalstillactive/unachieved.
Relation: channel-derivative-clarification.

## 2026-11-02 — Complete timeJVP controls and close nominal droplet-shape diagnosis

The sole chemical-row1/physical-output4 cold5000 and all six owned finite stages
completed/exit0; owner and children exited, no later queue. Exact original model/
fullSOAP, initial/final input banks and ALL actual times/geometry arrays match
the original uniformJVP control. All5000 continuous-time key draws/strata and99
rolling refreshes replay; numerical gates unchanged. Independent240time/full-
space diagnostics completed on nominal and final-pool geometry. No new FEM,
evolved training labels, masks, output map, hard projection or fitted probe
initialization. No default/SOTA/Git/history/cleanup change.

TimeJVP/fresh continuous strata alone gave modest improvement over uniformBDF40
(phase5.3677% ->4.9726%, terminal7.1787% ->6.8860%). Keeping that JVP scheme and
changing ONLY chemical-row normalizer4->1 (chemicalMSE16x, output/boundary4
unchanged) gives phase1.1498%, terminal1.2157%, velocity2.7100%, pressure4.1186%.
Terminal minority19.9952% ->3.5462%, contour10.3223%R0 ->1.7140%R0,
IoU80.6076% ->96.5400%; five actual contour panels were inspected and the large
late flattening mismatch is greatly reduced. All13 saved minority errors<=4.56%.
This satisfies the nominal-development physical-shape goal as well as the
working principal-field error target. Archive the completed task and clear the
active dashboard; retain explicit one-initialization/one-FEM-geometry scope.
Unseen-geometry and repeat-initialization accuracy are not established.

Raw chemical consistency improves (terminal RMS.09934 ->.03147; independent240
nominal mean-RMS.09376 ->.02452), but raw CH mean-RMS.003629 ->.004720 increases.
Do not interpret lower total/one-row loss as better accuracy or claim every PDE
residual decreased. Auxiliary pooledmu16.79% and small terminaluy49.57%relative
(absoluteRMS.00404) remain explicit limitations. No exact GMLS mass/continuum
convergence claim. This evidence favors addressing coupled-law loss balance
over attributing late shape mainly to BDF truncation, without a universal or
multi-seed causal claim. Reject further automatic dt/FEM/hyperparameter queues
now that the requested finite diagnosis/nominal optimization is complete.

Final continuation added only a read-only actual-history/rawRMS plotting helper
and records; production numerical code unchanged. Source plot and all figures
are external, no generated media added to Git. New helper AST/JSON/link/diff
checks pass; previous focused3new/3legacy contracts remain valid. Relation:
docs/tasks/archive/channel-derivative-clarification.md and final
channel-chemical-scale-validation.json.

## 2026-11-02 — Increase only smooth channel indentation for the next trial

Use nominal upper/lower(.18,.12) instead of(.12,.08), preserving the compact
center2/half-length.9 shape and all initial/material/inlet/time parameters.
Minimum nominal channel height changes.80->.70 (12.5% narrower); higher local
speed should arise from the same imposed flux, not a separate driving change.
Prospective stronger-family prior[.06,.20] retains positive minimum height.60.
Keep width128/FP32/SOAP/JVP40/online pool and chemical output4/row1 recipe.
First independently refine the new localFEM reference and evaluate the frozen
parent operator as an explicitly labeled extrapolation test. Only if that is
insufficient, use one finite cold5000 stronger-family run via canonicaltrain.py.
Reject simultaneous inlet/material/architecture changes or reuse of the mild
geometry's evolved reference, which would confound the trial. No indefinite
queue/default/SOTA/Git/cleanup action. Relation: channel-stronger-constriction.

## 2026-11-02 — Screen stronger geometry with the actual GMLS boundary index dtype

The input-prior helper's initial-bank branch cast only domain neighbors to
int32, leaving the newer boundary_neighbors as FP32. Correct it to preserve
both integer index arrays, matching canonical online.build_input; no operator
weights or training arithmetic change. Actual production nominal(.18,.12) and
prior-corner(.20,.20) payloads now pass shape/dtype/domain+boundary reproduction
checks. Minimum heights.70/.60, maximum Laplacian condition2.8566e6<1e9,
polynomial errors<2.84e-11. Full202-draw prefix screen is still required before
any stronger-family training. Relation: channel-stronger-constriction.

## 2026-11-02 — Train the stronger geometry family after a bounded frozen extrapolation

New localFEM trio and full202+16 input screen PASS. Spatial maximum-time errors
phi1.6116%,u1.4329%,p2.4019%; temporal phi.9265%,u.2813%,p1.9983%. Keep original
gates. Frozen original checkpoint transfer passes source replay4.7684e-6 and
new hardIC/wall/flux checks without changing weights. New nominal phi3.2529%,
terminal4.4658%,u2.9881%,p14.4499%; terminalminority12.8749%,contour6.7792%R0,
IoU81.7901%. This is extrapolation beyond originaluppermax.14 to.18, not a new
trained solution. Shape and pressure degrade enough to justify the previously
declared ONE cold5000 stronger-family trial with the unchanged successful
chemical-row1/JVP40/SOAP recipe. Do not tune physics or loss from reference.

The existing finite train.py owner now accepts explicit --geometry-control,
separate from unchanged same-geometry --comparison-control. Strict config
comparison permits only four wall/prior values and artifact paths. Compare
actual cold model/fullSOAP bytes and all time/condition/online draw IDs;
geometry arrays intentionally differ and each canonical input stream must be
independently reconstructed. No false same-geometry/primal-parity claim.
Two guard/tamper tests PASS0.036s; AST/ref/input/actualsourceconfig gates pass.
No production network/PDE/optimizer arithmetic change. Owner/helper copies are
preserved at launch. This launches no extra FEM, retries, later studies,
default/SOTA/Git or cleanup. Relation: channel-stronger-constriction.

## 2026-11-02 — Include peak constriction response in the final stronger-case figure

All stronger-family5000/finite audits completed/exit0 and geometry-only cold/
time/draw-identity proof passes. Across all13 saved snapshots, minority L2 peaks
8.7984%, contour4.1861%R0; terminal4.8688%/2.4662%R0/IoU93.0197%. Inspecting
only the automatic0/1.5/3/4.5/6 gallery misses peak flattening at t4.0: predicted
x-span/y-span1.4096 versus FEM1.2996. This remains an approximately8.5% shape-
amplitude bias in the harder pilot, despite overallphi1.9470%. Include t4 in
an explicit matched-query frozen/cold/reference contour comparison and report
the limitation; do not present only terminal L2 as full shape agreement. This
is a completed finite stronger-case trial, not a further optimization queue or
population/SOTA claim. No new training/physics/labels. Relation:
channel-stronger-constriction.

## 2026-11-02 — Close the finite stronger-constriction pilot without changing defaults

Completed the predeclared geometry-only cold5000 and every owned finite audit,
including actual coldstate/time/condition/draw identities and independent input
reconstruction for each different geometry family. All owners/children exited;
no later queue. Newnominal localFEM/flow gates remain unchanged and passed.
Pure-physics online training uses no evolved labels or extra solver trajectories.
Phi1.9470%,terminal1.6625%,u3.0587%,p3.9455% versus frozen extrapolation
3.2529%/4.4658%/2.9881%/14.4499%. Terminalminority4.8688%,contour2.4662%R0,
IoU93.0197%; worst savedminority8.7984%. This meets the finite first harder-trial
scope; it is not mild-case-level shape precision or validated population error.
Peak t4 x/y-span1.4096 versusreference1.2996 remains explicit in finalplots and
records. Preserve that limitation; no automatic further tuning.

Archive the task, clear active dashboard and preserve both cases/reference/
frozen/cold outputs. Opt-in preset only; no default/SOTA/Git/cleanup action.
Training wall1926.685s,warm.288946s,activepeak7.996GiB; all generated media remain
external. Two focused guards/state/time-tamper tests pass0.036s; seven AST,
JSON/link/actual-figure/diff checks pass. No unchanged expensive suite repeated.
Relation: docs/tasks/archive/channel-stronger-constriction.md and corresponding
channel-stronger-constriction-validation.json.

## 2026-11-02 — Save the current channel implementation before loss-balancing changes

User authorizes a local commit of current code before further modification.
Review and preserve accumulated NS–CH source/configurations/tests and compact
research records on local dev, retaining external weights/figures/data paths.
Do not infer push or main merge authorization from this commit-only request.
Reuse unchanged completed numerical validation, add syntax/content/whitespace
checks, and make no new loss/training change during the checkpoint operation.
Reject blanket staging of ignored generated artifacts or history rewriting.
Relation: current-channel-code-checkpoint.

## 2026-11-02 — Test all nine adaptive weights with raw residuals and exact full-time gradients

User requests implementation after explicitly saving current code ondev at
b2dff4b. Extend existing stopped inverse-L1-gradient/EMA balancing, honestly
distinguished from original learned GradNorm, with explicit grouping=terms.
Set all used residual divisors1 in a separate stronger-geometry research preset;
retain muoutput4/streamoutput.2/pressureoutput1 and every physical/model/input
setting. Previous successful fixed-scale default/control remains untouched.

Accumulate each part's full40-time parameter gradient before taking its norm,
then compute stopped EMA/clipped weights and one joint weighted update. Refresh
every100updates; other updates reuse weights and eight-time blocks. Reject
averaging block norms, updating weights per block, or changing SOAP between
blocks. Preserve absent-grouping legacy arithmetic and unsupported combinations.
First prove gradients/oneSOAP/actualsmalltraining, then boundedproductionprobe
and ONE cold5000 with same initial model/SOAP and actualtime/geometry identities.
Compare physical L2/shape rather than differently scaled loss magnitudes.
No newFEM/default/SOTA/Git/cleanup or unbounded experiment queue.
Relation: channel-allterms-gradnorm.

## 2026-11-02 — Qualify one raw-residual nine-weight cold5000 control

Seven focused tests PASS136.435s and production102-update probe EXIT0 with all
gradients/weights finite. Includes ordinary and refreshed weight branches with
full40-time gradients. Held.288800s,warmrefresh2.794011s,meanwarm.313604s versus
fixed-scale control.288946s. Probe peak20.875GiB includes compilation/autotune;
32GiB5090 fits and GPU context exits. Reused exact reference/input screen and
strict allowed-config comparison pass. No fitted probe state is imported.

Launch the single declared cold5000 through canonicaltrain.py/finite owner with
--balance-control, keeping actualcoldmodel/fullSOAP/input/time equality gates,
nine-weight schedule/EMA/objective audit and physicalfield/shape diagnostics.
No further experiment/reference/default/SOTA/Git/cleanup queue is authorized.
Accuracy is unknown until measured; preserve old fixed-scale result regardless.
Relation: channel-allterms-gradnorm.

## 2026-11-02 — Retain nine-term adaptive weighting as opt-in after the matched comparison

The one declared cold5000 and all six owned stages completed/exit0. Exact cold
model/fullSOAP, every initial/final input and actual time/geometry draw match;
all50weight refreshes/objectives replay and90saved source byte checks pass.
Seven focused tests and finite102-update resource probe remain valid. No
evolved labels, physics/output-map/reference/sampling changes or extra studies.

Raw-adaptive phi2.8770%,terminal2.6360%,u5.1258%,p8.2671%,mu38.9275%, versus
fixed1.9470%/1.6625%/3.0587%/3.9455%/19.5989%. Terminalminority7.6886% versus
4.8688%; worst13.3838% versus8.7984%. Peak t4 flattening is less accurate:
x/y-span1.51677 versus FEM1.29955 and fixed1.40958, included in inspected plots.
Independent240-time probes show smaller boundary residuals but larger CH and
chemical residuals: gradient-norm equality did not deliver better physical
accuracy at the same budget. Do not label all GradNorm variants ineffective or
claim population/cross-seed accuracy from this one nominal/initialization test.

Keep the explicit nine-term/all-divisors1 entry and validated exact-time-block
implementation, but retain successful fixed-scale recommendation/defaults and
artifact current_run. Training warm.315596s(~9.2%overhead), wall2165.832s,
recorded peak~21.0GiB including compile/autotune. Close/archive the finite task;
no automatic further training, newFEM, default/SOTA/Git or cleanup action.
Relation: docs/tasks/archive/channel-allterms-gradnorm.md and compact receipt.

## 2026-11-02 — Select validated fixed residual normalization as the actual channel default

User explicitly chooses fixed weights after the nine-term raw-adaptive control
underperformed. Select the completed stronger-channel width128/SOAP/FP32/GMLS/
JVP40/rolling/fixed-normalization recipe through a new train_default wrapper.
CH divisor.2, chemical-row1, chemical-boundary4, outputmu4; no adaptive balance.
Use fresh automatic run names rather than the existing historical result name.
Do not change train_operator.py's inherited legacy factory, which would create
cycles and alter dozens of explicit controls. Preserve saved configs/paths and
all optional research presets. This is default selection, not a new accuracy,
population or cross-seed validation; no new training/FEM/Git operation.
Relation: channel-fixed-normalization-default.


## 2026-11-02 — Distinguish GMLS neighborhood differentiation from nonlocal continuum operators

User asks whether the channel GMLS may be called nonlocal to align examples.
Code inspection confirms degree3/36-neighbor first-derivative and Laplacian
functionals, not a regional integral target. Compadre describes generalized
finite-difference stencils; primary Sandia GMLS literature classifies this use
as localized meshfree differentiation. Recommend neighborhood-based meshfree
differentiation as the shared framework, explicitly naming integral nonlocal
and GMLS realizations. A nonlocal numerical-stencil description requires that
restricted definition; reject relabeling the continuum PDE or claiming the same
kernel, all-spatial-AD removal or automatic Neumann conditions. Time JVP and
AD streamfunction curl remain. No numerical/configuration/Git changes.
Relation: docs/tasks/archive/channel-gmls-terminology.md.


## 2026-11-02 — Test a moment-corrected original integral kernel on the stronger channel

User authorizes an actual integral-operator accuracy control. Use the existing
2D quadratic radial kernel k=120/(pi*delta^4)*(1-r/delta)^2 and actual nodal
volumes; horizon delta=.075, degree3 moment constraints, capacity128 padded
without truncation. Baseline gradient coefficients are k*V*xi/2 (full-ball
second moment=2I), Laplacian k*V. Correct each baseline coefficient vector by
the minimum weighted-norm perturbation satisfying the derivative moments of
centered nonconstant monomials through degree3. Derivation: with B containing
scaled Taylor monomials and W=diag(k*V), a=a0+W*B*(B.T*W*B)^-1*(t-B.T*a0).
Evaluate on neighbor-minus-target physical fields; use QR, not normal equations.
Thus the interior Laplacian retains the original kernel's unconstrained
component, while truncated wall/inlet/outlet supports reproduce derivatives
without imposing an unphysical natural-flux closure. This is a documented
adaptation of reproducing constrained nonlocal quadrature (Trask et al. 2018,
https://arxiv.org/abs/1801.04488) and higher-order NOM moment construction
(https://doi.org/10.1007/s00366-021-01537-x, equations26--34), not a novel method
or the exact original symmetric regional pair matrix. Weighted least-squares
algebra remains related to GMLS. No pair symmetry, automatic Neumann, exact
mass/energy or incompressible discrete stability is claimed.

Keep explicit physical BC losses/hard lifts, AD streamfunction curl/timeJVP,
fixed normalization, architecture/SOAP/seed and geometry/time draw identities.
Only operator/payload shapes and named research selector change. Require
polynomial/corner/off-node tests, smooth and no-slip layer refinement, complete
input-only construction checks and a finite GPU probe before one cold5000.
Reject the known-invalid bare regional wall Laplacian and closed-adjoint open
divergence. Preserve the current default/reference/results; no newFEM/Git.
Relation: channel-integral-nonlocal-control.


## 2026-11-02 — Retain the validated integral channel control as opt-in

One authorized cold5000 and all six owned stages exit0; strict actual initial
model/fullSOAP and all unchanged initial/final/evaluation geometry, encoder,
quadrature and sampled time/draw identities match. Six focused tests,220input
constructions and finite7-update full-time gradient probe pass. No fitted probe
state or evolved labels enter training. Direct-path source/state checks pass.

Integral moment phi2.0714%,terminal1.8767%,u2.6915%,p3.8079%,mu18.0335%, versus
GMLS1.9470%/1.6625%/3.0587%/3.9455%/19.5989%. Terminal minority5.4998% versus
4.8688%, IoU91.6397% versus93.0197%; worst saved minority8.7730% versus8.7984%.
Peak t4 remains too flat: aspect1.42038 versus GMLS1.40958 and FEM1.29955,
explicit in inspected contour comparison. Warm.425587s versus.288946s,
coldwall2619.880s versus1926.685s, peakactive8.432GiB. Independent240-time
probes complete; their differing discrete residuals do not measure continuum
error. Physical AD-curl divergence remains near roundoff while approximate
integral divergence is a separate diagnostic.

This establishes an empirical integral-kernel differentiation route with close
accuracy in one nominal/initialization test, not stable superiority, population
accuracy, automatic Neumann closure or a conservative nonlocal NS theory. Keep
fixed GMLS default/control/reference and all old results. Close/archive task;
no new FEM, default/SOTA/Git/cleanup or further experiment.
Relation: docs/tasks/archive/channel-integral-nonlocal-control.md and receipt.


## 2026-11-02 — Recommend a controlled random-wall microchannel family

User asks for physically meaningful geometry diversity beyond the shared-center/
width two-amplitude channel. Current aperture .60--.88 exceeds droplet diameter
.44 across the prior; one nominal plot does not measure population response.
Recommend independent smooth upper/lower wall functions, with amplitude, finite
correlation length and minimum aperture controlling repeated, staggered throats.
Position alone can mainly shift event timing; widths/slopes/spacing influence
deformation history. Preserve fixed IC/flow/materials, stationary walls and
straight inlet/outlet; retain the generic geometry point-token encoder. Compare
shape/centroid/pressure histories rather than terminal background-dominated L2.

Primary microfluidic-constriction experiments support this motivation; rough
fracture wetting/trapping is a broader analogue requiring additional physical
validation. Avoid initial arbitrary high-frequency roughness or an automatic
pinchoff target. Only a CPU geometry preview was produced:8B-spline coefficients
per wall,5legal samples, illustrative aperture[.55,.70]/slope1.25. These are not
qualified solver/training settings. Production needs unified JAX/FEM geometry,
regularity/curvature/resolution and integral horizon/capacity checks, followed
by a few trajectories establishing actual shape diversity before training.
No numerical/default/reference/Git change or automatic experiment queue.
Relation: docs/tasks/archive/channel-random-wall-design.md.

## 2026-11-02 — Checkpoint before the accepted random-wall implementation

User accepts the smooth random-wall design and requests commit before attempting
it. Save accumulated validated source/config/tests and compact records locally on
dev first; no generated weights/figures/data, push or history rewriting. Then
implement the new geometry as an explicit opt-in family, keeping old single-bump
identities and current defaults. Qualify shared geometry, inputs/operators and
independent trajectories before claiming physical diversity or NO accuracy.
Relation: channel-random-wall-pilot.

## 2026-11-02 — Qualify C3 random spline walls without changing NS–CH physics

Local checkpoint3ac7070 completed before numerical changes, as requested.
Use eight positive quartic B-spline coefficients per wall and a compact septic
C3 taper on[1.15,2.75], width.35. This upgrades the illustrative cubic preview's
regularity. NumPy/JAX use the same Cox–de Boor formula; independent SciPy
piece-polynomial extrema bound minimum aperture[.55,.70], slope1.25 and
curvature16. Uniform coefficient proposals[.01,.45] are conditioned by these
explicit geometric constraints with a finite10000-attempt rejection budget.
This is a conditional coefficient prior, not independent uniform accepted walls.

Keep model/IC/materials/BCs and the width128/SOAP/FP32/integral/timeJVP40/fixed-scale
recipe. Extend parameter dimension explicitly while preserving legacy two-value
RNG and payload arithmetic. The network still sees physical wall/domain points;
coefficients construct geometry, normals, operators and hard lifts only. Freeze
three independent reserved draws before solving or looking at model scores, plus
one declared nominal development geometry. Independent FEM trios must pass old
space/time gates before neural accuracy assessment. Keep old defaults/results.
Relation: channel-random-wall-pilot.

## 2026-11-02 — Resolve random-wall chord geometry before neural accuracy comparisons

Two reserved random curves put96x40midpoint queries outside the old40x16FEM
polygonal wall; this is a coarse geometry/export failure before evolution, not
PINO evidence. Add exact chord-domain query preflight, forbid extrapolation and
select64x24/96x36space refinement with the same dt.05/.025 and original gates.
All four actual64intervalwalls clear their diagnostic queries by>.0067. Retain
attempt01outputs/logs and reuse any complete64x24/.025exports only after explicit
identity/query/metadata checks. Physical equations and boundary conditions remain
unchanged; old single-bump reference/default remains valid and untouched.
Relation: channel-random-wall-pilot.


## 2026-11-02 — Hand off one finite random-wall trial after reference qualification

Full220input-only prefix passes83.94s, maxcondition250.93/poly4.57e-12;
17unique focused checks pass after repairing one synthetic zero-minority metric
fixture. Actual6-update SOAP/JVP/integral/rolling training and reconstruction pass;
old GMLS evaluation inputs reproduce saved arrays exactly. Reuse only the two
complete64x24/.025reference exports after explicit identity/query/grid/dt and
byte checks; qualify every new96x36trajectory independently.

Own the remaining authorized attempt in one detached finite supervisor: wait for
its exact FEM owner identity, require all4gates, export actual shape/response plots,
7GPUresource updates (discard state, stop if insufficient32GiBheadroom), then ONE
cold5000 throughtrain.py/finite owner with cold-state/time/draw audits and all3
predeclared unseen evaluations. No automatic retry, newFEM, recurring monitor,
extra training or default/SOTA promotion. Journal failures explicitly and keep
Python sources frozen during training. Keep task active until results reviewed.
Relation: channel-random-wall-pilot.

## 2026-11-02 — Plot the actual saved random-wall endpoint without changing live training

User requests physical fields during the declared cold5000. This preset saves
checkpoints only at5000; no intermediate trained state exists on disk. Retain
live training/source/configuration and wait for its actual completed endpoint,
rather than substitute an old experiment or inject code into the GPU process.
Add only a docs/tasks postprocess helper, outside the frozen training snapshot.
Compare saved phi/speed/pressure against the identical refined FEM at saved
snapshots; use fixed physical contour zoom without centroid/shape correction.
Pressure begins att.5 because initial pressure is unprescribed. Interpolation is
spatial display only; verify raw arrays/identity and L2 against the run summary.
No additional model/PDE/FEM solve, fitting, budget extension, default or Git action.
Relation: channel-random-wall-pilot.


## 2026-11-02 — Test larger random-wall geometry batches and network for10k

User requests more geometry samples, a wider network and10000updates; latest
steering asks directly about B8 or16. Select one explicit cold192/B8/10000
trial, with4attention heads (dimension48) and unchanged depths/Fourier features.
Keep the same physical problem, integral operators,16-slot online pool, SOAP/LR,
40fresh continuous time samples, fixed nine-term scales and reserved3references.
Use timeblock2 instead of8 to bound active memory; average all20block gradients
at the same parameters before one clip/SOAP update. This changes reduction order,
not the mathematical full-time mean. B16 is deferred: twice the work, repeated
geometry draws from the16-slot pool and no established accuracy benefit.

Qualify the actual full gradient/SOAP and nominal query on5090-32GB, retaining
the16input pool, then start ONE finite cold10000 through canonical train.py
only if it fits. Extend the input-only prior screen to402online draws (zero
PDE/FEM). Actual unfitted model/fullSOAP must match saved pre-probe state; fitted
probe state is discarded. Old5k reference/default/result remain intact. This
combined capacity/batch/budget change cannot identify separate causal effects,
and is a cold experiment, not an exact rolling-pool continuation. No Git or
cleanup authorized. Relation: channel-random-wall-pilot.


## 2026-11-02 — Re-measure the interrupted capacity trial on RTX PRO6000

User replaced the5090with RTX PRO6000Blackwell Server Edition(97887MiB) and
requests actual training-time measurements. Old runner/child PIDs are absent,
GPU is idle and only unfitted initial model/SOAP files exist: preserve all old
artifacts and mark that external interruption, not a completed/recoverable run.

Benchmark identical width192/B8/Nt40/FP32/SOAP/integral/JVP/fixed-loss inputs
with timeblock2, then explicit timeblock8 on the larger memory card. Keep the
full16-slot bank on device; synchronize complete gradients and optimizer updates,
cover two SOAP refresh cycles after compilation, and discard fitted probe states.
Reuse the validated402-draw input prefix and existing FEM, because operators,
geometry prior, data seeds and query sets are unchanged. Changing timeblock
changes reduction order but not the mathematical40-time mean. No claim of
bitwise-identical trained trajectories or accuracy follows from timing.

If the new configuration passes resources, use the measured faster block size
for ONE replacement cold10000 under the earlier authorized budget, with fresh
run path and the same finite audits/3held-out cases. This is not exact resume
of the interrupted150steps. Keep old controls/defaults, no FEM/cleanup/Git.
Relation: channel-random-wall-pilot.


## 2026-11-02 — Use PRO6000 memory aggressively through time blocks

User explicitly asks to fill available GPU memory more aggressively. Target
actual live peak roughly85--90GiB, distinguishing it from allocator reservation.
Retain width192/B8/Nt40/all physics/loss/SOAP and fixed seeds/inputs. After the
current block8probe, test block10and20(and40if viable) with explicit95%allocator
fraction. Inspect compiled full-step temporary/output memory plus existing live
buffers before executing a candidate; record an explicit memory-preflight skip
when it exceeds the budget. Never silently shrink a block after failure.

Compile synchronized full gradient/SOAP, preserve one update after the complete
40-time mean and discard fitted resource states. Choose measured throughput,
with <=95%physical and97%allocator predicted/live peak giving small runtime
headroom. This changes execution/reduction order, not the physical objective.
Only one replacement cold10k after qualification; no newFEM/default/Git/cleanup.
Relation: channel-random-wall-pilot.


## 2026-11-02 — Raise only the aggressive allocator fraction to97%

Block20compiler preflight estimates94319245389bytes(87.841GiB), versus the
initial95%-allocator/97%-pool gate93969114955bytes(87.516GiB): it was explicitly
skipped before optimizer execution, exceeding that gate by only.326GiB.
Physical GPU capacity is95.593GiB. Under the user's aggressive-memory request,
retry only the resource check at explicit97%allocator, retaining95%physical/
97%allocator live-peak headroom and the same B8/Nt40/width192/physics. Preserve
the first skip and exact compiled estimates. No fitted state existed or is
imported; no automatic numerical fallback or newFEM. Relation: random-wall pilot.


## 2026-11-02 — Select measured block20/97%allocator for the replacement cold10k

All eleven complete aggressive-resource updates and nominal finite queries pass.
Actual peak94548858880bytes=88.0555GiB (~92.12%physical), mean warmed update
1.886506s. Same PRO6000block8is2.390149s/40.1859GiB; block2is4.704753s/18.8824GiB.
Original5090block2is4.524410s/18.9841GiB. Full40-time/B8 objective, model and
optimizer unchanged, but floating-point/hardware trajectories may differ.
All tested actual initial model/fullSOAP bytes equal the old unfitted state.

Select explicit20-time blocks(two gradients per update),97%allocator and one
replacement cold10000 through train.py/finite owner. Resource/config/input/GPU
identity gates pass; actual formal unfitted model/fullSOAP bytes match probe.
Reuse reference/input prefix and retain all old/skip files. Meets aggressive
utilization target; no further40-block trial, no claim that untested sizes cannot
fit or that timing establishes accuracy. Pure10kestimate5.24h,500updates15.72min,
plus compile/eval/audits. No SOTA/default, physical scheme, FEM, Git or cleanup.
Relation: channel-random-wall-pilot.


## 2026-11-02 — Show saved fields honestly and prepare the first live-run checkpoint gallery

The user requests physical fields while the new PRO6000 trial is near3000
updates, before its first5000model snapshot. Its metrics monitors retain no
saved physical arrays. Show the completed old128/B2/5000fields with explicit
old-run labels; never present them as new192/B8 predictions or substitute the
unfitted initial state. Keep the running trainer/source/config untouched.

Prepare one finite CPU-only postprocessor waiting for the explicitly named
5000snapshot and a later completed update (or final summary), ensuring the
non-atomic checkpoint writer is finished. Reuse existing partial metric replay,
field plotting and droplet diagnostics; compare replay to the actual5000log.
This is read-only model evaluation, with no extra training/FEM, optimizer
recovery, repeated monitoring service, new accuracy claim or Git operation.
Relation: channel-random-wall-pilot.


## 2026-11-02 — Evaluate the same three reserved geometries at the first new snapshot

User explicitly requests other-geometry evaluation during live training. Use
all three already qualified random-wall references, without model-score case
selection or a new FEM solve. Execute a CPU-only5000snapshot evaluation for
the older128/B2model now, checking against its saved cohort metrics, and queue
the corresponding192/B8snapshot after its nominal replay succeeds. Keep the
canonical10ktrainer, source snapshots, geometry stream and final audits intact.

Use the existing physical field decoder, manifest/reference gates and metric
functions; label this partial-checkpoint evaluation separately from a complete
online-input audit. Report per-case/global/terminal/minority errors plus raw
zero contours and hard IC/wall/flux checks. CPU code uses explicit finite waiting
and bounded affinity; no trained-state import, optimization or PDE-reference
recomputation. This reused3-case cohort is a limited validation estimate, not a
new large blind test. Relation: channel-random-wall-pilot.


## 2026-11-02 — Complete the interrupted5000preview directly from the saved snapshot

At5200updates the new ckpt_005000.eqx exists, but nominal preview PID90219is
absent and its screen is dead while status still says waiting. No partial
fields/proof or preview image exists. Training owner67622/child67633is healthy;
reserved evaluator92372is alive waiting for the missing nominal replay. Exit
cause is unconfirmed; do not describe this as a numerical/training failure.

Preserve that stale status as an interrupted-waiter receipt and run the exact
existing CPU nominal replay/field/droplet tools synchronously with a new explicit
stage journal. The actual later-update journal establishes checkpoint writing
is finished. Let the existing reserved evaluator consume the resulting replay
proof, rather than launch a duplicate cohort job. Keep101trainer source bytes,
checkpoint/model/config/optimizer/training untouched; zero FEM or extra training.
Relation: channel-random-wall-pilot.


## 2026-11-02 — Render the imminent10000snapshot while final audits continue

User requests current physical fields with training already at9900/10000,
roughly three minutes before the actual final snapshot. Wait for the saved
completed train summary/10000checkpoint instead of redisplaying the5000fields.
Reuse CPU snapshot-cohort evaluation for the same three qualified references
and saved-array nominal gallery. Keep these external preview outputs separate
from the finite owner's formal final input/capacity/fresh-time/cohort audits.

Figures may show actual10000predictions once saved/replayed, but do not claim
all final audits completed until their actual exit codes and receipts pass.
No source/model/training/settings modification, new FEM, duplicate optimization
or change of the predeclared geometry cohort. Relation: random-wall pilot.

## 2026-11-02 — Promote the completed random-wall operator to the channel default

User accepts the final fields and explicitly requests default promotion and a
local commit. The finite cold10000 owner has now completed all ten stages with
exit0, including actual rolling-input/cold-SOAP replay,240fresh-time probes,
three predeclared reserved geometries and101historical source-byte checks.
Select the measured width192/B8/Nt40/timeblock20/SOAP/FP32/integral/JVP recipe
through train_default.py, preserving every historical preset. Use fresh automatic
run names and runtime seed provenance; do not import the trained checkpoint.

This execution needs about88.06GiB active memory and an explicit97%allocator
on the qualified96GB PRO6000. Document that requirement and retain explicit
block8/block2 alternatives; no silent memory fallback. Final nominal phi2.678%,
u1.670%,p5.893%; the same three reserved cases average1.840/2.016/5.412%, with
mu15.917%. This is finite reused-cohort evidence, not a broad population or
cross-seed guarantee. Do not substitute the unsaved8500scalar minimum for the
actual10000weights. Commit source and compact records to local dev only; no
merge/push or generated weights/figures. Show complete raw convergence against
the older128/B2/5000control; width,batch,budget and hardware differ together.
Pin the historical integral ancestor, geometry-preview helper and legacy-RNG
test to the explicit stronger GMLS factory: they previously imported the moving
default, which would create a circular configuration import after promotion.
Serialized historical preset values must remain equal to the saved snapshots.
Relation: channel-random-wall-pilot.


## 2026-11-02 — Organize four completed PINO examples and defer longer channel training

User requests setup/strategy/result summaries and one3--5sample evolution figure
per main PINO example, plus a root overview. Use the four actual completed
operators, not the prescribed-flow twophase2d pilot. Cross-check saved configs,
metrics and sample identities; distinguish graph/nonlocal and local-FEM targets,
and small illustrative cohorts from larger held-out evaluations. Keep a bounded
set of necessary documentation figures in the examples and raw weights/data
external, rather than copying whole galleries or historical plots.

User proposes a future channel extension to20000updates and lower final learning
rate, explicitly says not urgent. Record as deferred, without launching a run or
inventing a final LR/restart policy. This turn authorizes documentation/figures,
not training or a new Git commit/push. Relation: pino-readme-overview.


## 2026-11-02 — Keep exactly four portable PINO documentation figures

Delivered one actual multi-sample/five-time PNG in each example assets directory,
total1878517bytes(1.79MiB), each below the1MiB repository guard. This bounded
set is necessary for the requested portable README illustrations; do not track
full galleries/arrays/weights or require restoring local report images to view
these summaries. Preserve all old README bodies in folded detailed sections.
Record direct inputs and sample-selection protocols in a small JSON manifest and
one reproducible saved-field plotting script. Updated index documentation of the
already selected channel default, without changing its strategy or old metadata.

Checked the8/64/8/3evaluation scopes and distinct native/local targets. Three
reserved channel cases and eight reused spinodal cases remain limited validation
cohorts. No new training/FEM, continuation or Git operation follows from this
README task. The20000/lower-final-LR proposal remains deferred. Relation:
pino-readme-overview.


## 2026-11-02 — Centralize README figures and publish the documentation

User explicitly asks for a single assets/images directory, then commit/push.
Use assets/pino/<case>.png for the four selected figures, preserve exact PNG
bytes and update all current README, generator and provenance paths. Add a short
asset policy/readme; retain1MiBper-image/2MiBtotal limits and external raw fields/
weights. The previous per-example asset locations are superseded, not duplicate
copies. No regenerated scientific result or numerical strategy change.

Publish accumulated four-PINO README work plus this path change using the
required devcommit -> main regular merge -> origin/mainpush workflow. Keep dev
local, preserve existing commits, and verify the actual remote branch reference.
The deferred channel20000/lower-final-LR idea remains unlaunched. Relation:
pino-readme-assets-publication.


## 2026-11-02 — Record actual main-only documentation publication

Committed the complete four-PINO README work and centralized exact-byte figures
on dev78517a5. Regular mainmerge25aa17a includes the prior validated local
NS--CH/default commits; actual origin/mainpush and separate remote SHA equality
both pass. Only four curated PNGs,total1.79MiB,are added as binaries. Preserve
all existing external artifacts and the deferred20000/lower-LR proposal.

Archive the completed task and publish this compact receipt using the same
regular dev -> main -> origin/main workflow. No devpush,history rewrite,new
training/FEM or numerical retuning. Relation: pino-readme-assets-publication.


## 2026-11-03 — Recommend boundary-function coupled phase/displacement operators

Decision: complete the traction feasibility discussion as a comparison of
displacement-driven coherent precipitation, chemical-potential/flux-driven
chemoelastic phase separation, and multivariant ferroelastic transformation.
Recommend smooth displacement curves first for code reuse and exact boundary
lifting; retain boundary supply as a distinct practical alternative and
multivariant transformation as a higher-risk extension. These are proposals,
not selected numerical models or validated new PINOs. Reason: user wants a
boundary-conditioned example to complement initial-condition/geometry inputs.
Rejected: inferring implementation authorization, copying periodic spectral
mechanics to a bounded problem, promising morphology from arbitrary loading,
or projecting constant mass in an open supply-driven system.

Check nonuniform-load sensitivity: constant stiffness/linear eigenstrain with
uniform added stress can add only constant chemical potential to conserved CH.
Keep bidirectional elastic-energy coupling, compatible loading/initial data,
explicit mixed-field scales and independent local/nonlocal boundary validation.
No source/default changes, training, reference solves or Git mutations.
Relation: archived traction-conditioned-elastic-pino-analysis.


## 2026-11-03 — Illustrate boundary response without inventing solved morphology

Decision: show the same initial precipitates under three prescribed displacement
patterns, with weak-response and hypothetical stronger-response outcomes shown
separately. Label all terminal shapes as conceptual, not PDE predictions; keep
reference coordinates and distinguish displacement arrows from external forces.
Reason: user correctly questions whether boundary-conditioned precipitation
would yield enough sample diversity. Rejected: promising shape separation,
exaggerating a solved result, or starting simulations from a sketch request.
Uniform added stress can produce only constant chemical-potential change under
constant stiffness/linear eigenstrain and closed CH, so response screening is
needed before promoting this candidate. Relation: elastic-boundary-response-sketch.


## 2026-11-03 — Authorize one cold20k channel run and four setup schematics

User explicitly activates the deferred20k/lower-final-LR experiment, asks to
start from scratch and detach training before drawing four PINO setup diagrams.
Select an opt-in preset that preserves the validated192/B8/timeblock20/ordinary
FP32/SOAP/integral/timeJVP/online geometry recipe. Reuse existing exponential
schedule with initial1e-3, decay interval2000, rate10**(-.2), floor1e-5 and
20000updates: endpoint~1e-5 versus old10k~1.6807e-4. This is an empirical
optimization choice, not a new numerical method or promised accuracy gain.

Use the same42runtime provenance/input stream for interpretable comparison,
with freshly initialized model and complete SOAP state, not a checkpoint load.
Reuse qualified same-shape/same-GPU memory evidence only with explicit narrow
config checks and extend the finite online-input prefix to the20k requirement.
A finite detached owner must run canonical train.py then existing final audits
and the same3reserved references; no FEM, automatic retries or further runs.
Do not promote the default before results. Defer the elasticity-boundary case
explicitly. Diagrams distinguish actual setup/input functions from illustrative
evolution and remain response content rather than copying new binary galleries
into Git. Relation: channel-cold20k-and-four-pino-setups.


## 2026-11-03 — Make four accepted setup schematics portable in the READMEs

User requests inserting each setup diagram into its example README. Export
lightweight static SVGs from the same prescribed input geometry under the root
assets directory, with compact fixed sample parameters and a CPU-only renderer.
These are setup/conditioning illustrations, not solved trajectories. Keep the
existing four evolution PNGs and10000channel default/metrics; the20k background
experiment continues unchanged. Reason: README portability cannot rely on
conversation-only HTML or local response paths. Rejected: remote embeds,
copying raw solution arrays, or changing numerical settings to redraw a figure.
Relation: channel-cold20k-and-four-pino-setups.


## 2026-11-03 — Publish setup schematics and preserve the running experiment

User explicitly requests commit/push of the four accepted setup figures and
READMEs, then a live training update. Include their compact parameter manifest,
CPU renderer, existing opt-in cold20k configuration/guard/finite owner/tests and
self-contained memory records so the published work is reproducible. Only the
four curated SVGs are new generated media (199768bytes); no temporary previews,
raw arrays, logs or weights. Use dev commit -> main regular merge -> origin/main
push, keep dev local and verify the remote reference. No history rewrite or
cleanup. Preserve the running trainer and its frozen Python bytes, and keep
the validated10k default until20k final audits complete. Rejected: silently
promoting an unfinished run, restarting training for publication, or adding
whole experimental galleries. Relation: channel-cold20k-and-four-pino-setups.


## 2026-11-03 — Verify published setups and retain the unfinished20k run

Actual payload commit devbaf211b and regular mainmerge4ab2d98 were pushed to
origin/main; independent remote reference equals4ab2d981091eb28f23523e1259062555187b43f6.
Only4new generated SVGs,total195KiB,are tracked; existing4evolution PNGs are
byte-identical. Staged content/artifact/link/syntax checks pass and all103live
frozen trainer sources remain unchanged. Publish this compact receipt with the
same currently authorized workflow; keep the active task for the20k endpoint
and prescribed audits. Same500-step development-geometry errors are similar
to the old run, with no established accuracy advantage yet. Rejected: treating
latest500-step L2 as a later optimizer step, cohort validation or final outcome.
Relation: channel-cold20k-and-four-pino-setups.


## 2026-11-03 — Restart the interrupted20k channel experiment from scratch

User reports an accidental shutdown and explicitly requests a new run from
zero. The old owner/trainer PIDs are absent, screen socket is dead, logs stop at
8800updates/latest8500monitor without a terminal exception, and the container
PID1 started recently. Preserve all old artifacts, including the5k model-only
checkpoint; do not call it a complete optimizer/pool recovery. Start a separate
fresh20k run with the identical192/B8/time20/SOAP/rolling/integral/JVP recipe and
LR1e-3 ->1e-5, using runtime42for comparison. No fitted state import.

The GPU is still a96GB PRO6000 but its physical UUID has changed from
GPU-65a147dd-84d3-89dd-c771-f0d2eac3664f to
GPU-c55d506d-0eea-666e-713c-3ca8e3d81c9f. Existing same-device memory evidence
cannot qualify it. Run the existing full-gradient11-update explicit97%allocator
resource probe on this device first; discard fitted probe weights. After success,
the unchanged finite cold20k owner must repeat the802-draw input construction
screen, verify fresh model/fullSOAP/input equality and run canonical train.py,
then the prescribed final audits. No FEM, automatic retries, numerical retuning,
default promotion, cleanup or Git history operation is authorized this turn.
Relation: channel-cold20k-and-four-pino-setups.


## 2026-11-03 — Explicit smaller time blocks after canonical-step OOM

New-GPU timeblock20resource probe passed(peak86.32GiB), but the actual
canonical train.py first-step executable failed with RESOURCE_EXHAUSTED while
allocating91.91GiB. Both owner/trainer terminated; no optimizer update completed.
The probe and production JIT wrappers have different auxiliary output trees,
so matching objective and array shapes did not guarantee matching compiled
temporary-memory use. Preserve this failed attempt and its logs; record the
preflight limitation rather than interpreting it as a successful full training
resource certificate.

Within the user-authorized cold restart, select the already supported timeblock8
execution on the same40sample time batch,192width,B8,physical loss and20k/LR
schedule. This accumulates five gradient chunks per optimizer update; it changes
floating-point reduction order and throughput, not the intended full-time loss.
Use a separate explicit opt-in config and narrow execution-time-block argument
in the budget guard/finite owner; preserve the existing strict20block route.
Qualify the8block on the actual GPU and confirm canonical optimizer updates,
with substantial memory headroom. Reject simply raising the allocator/memory
limits, hidden fallback, changing physics/sampling, checkpoint recovery or
calling this bitwise-equivalent training. No auto retry or default promotion;
one separately recorded corrective cold attempt from0. Relation:
channel-cold20k-and-four-pino-setups.


## 2026-11-03 — User selects36time samples in two18-time blocks

User says the8block peak40GiB underuses the96GB card, then explicitly
clarifies total36random time samples and timeblock18; geometry batch stays8.
Stop only the owned8block startup through its finite owner signal handler and
preserve its resource/input logs. Use a new cold20k opt-in36/18preset, with the
same network, physical horizon6, SOAP/LR/geometry inputs and rolling scheme.
This uses the existing equal-block implementation unchanged; no16+16+8tail
implementation, padding/masking or extra loss weighting is needed.

Keep the legacy40/20and explicit40/8guards strict. Add a narrow declared36/18
route in the owner/resource/config guard. Actual initial model/fullSOAP and
geometries must still match the completed control. Final geometry/slot/draw
prefix remains comparable; time arrays have different widths and must instead
be independently replayed against all36continuous strata using validate_run.
Do not claim exact40-time-prefix equality or isolate learning-rate effects.
Qualify the actual36/18resource and require canonical optimizer updates after
the earlier probe/production memory mismatch. No FEM, default promotion,
cleanup, automatic retries or Git operations. Relation:
channel-cold20k-and-four-pino-setups.


## 2026-11-03 — Explain channel cost from measured scale and actual differentiation

Respond to the timing question with the actual canonical300->400wall interval
(1.6265s/update), exact full-grid/query counts and inspected loss/derivative
sharing.9loss terms are summed before one parameter-gradient call per chunk;
current cost includes full15633nodes/B8/Nt36/K128and nested streamfunction
space/time JVPs. GNOT-style attention is associative linear, with spatial
preparation shared across times; do not claim a quadratic attention matrix or
9separate parameter backprops. These establish structural workload, not measured
component percentages. Keep the active job running; reject interrupting it or
launching another GPU benchmark merely to provide a qualitative explanation.
Relation: channel-cold20k-and-four-pino-setups.


## 2026-11-03 — Plot live convergence and the actual saved5k fields

User requests convergence curves and physical fields. Keep the36/18trainer
running on GPU; use existing CPU-only partial evaluation for the latest saved
checkpoint5000and independently replay its logged metrics against the same
qualified local FEM. Do not label live scalar monitor6000as available weights.
Plot complete current/old histories without smoothing or truncating the old
10k endpoint. Show phase/speed/pressure reference,prediction,error at saved
times, with positive-time pressure only because initial pressure is not fixed.
Add zero-contour overlap at equal physical zoom to expose droplet-shape error.
Use native saved arrays for metrics/contours; interpolation is display-only.
Reject interrupting training, GPU inference competition, invented new-checkpoint
fields or new FEM solves. Keep output media/arrays external and save direct
provenance/reproduction source. Relation: channel-cold20k-and-four-pino-setups.

## 2026-11-03 — Finish saved20k evaluation after diagnostic-count rejection

The canonical20k trainer exited0and published final model/fulloptimizer/pool;
saved-field/hard-constraint/input/time replay and phase-balance diagnostics also
exited0. The finite owner then rejected its stale240probe-time request because
240is not divisible by the user-selected18time block, before producing any
continuous-time diagnostic. Preserve that failed owner journal/log unchanged.
This is a post-training orchestration failure, not a failed training or PDE
accuracy gate. User now explicitly requests20kand the three reserved geometry
errors against10k, so finish those saved-model evaluations without restarting
or tuning training. Run the existing qualified3case cohort first; explicitly
use252independent stratified diagnostic times(14complete18-time blocks) in a
separate completion record, with the original probe seed. No runtime/source
fallback, changed training batch, new FEM, frozen numerical-source changes or default
promotion. Complete remaining saved-field/shape/gallery/source checks and
retain direct old/new provenance. Reject silently calling the original owner
successful, replacing240by a partial masked block, or using an earlier scalar
minimum instead of the actual20k model. Relation:
channel-cold20k-and-four-pino-setups.

## 2026-11-03 — Correct only the finite owner's18-block diagnostic count

The completed run exposed a deterministic orchestration bug: the opt-in18block
owner always passed240to diagnose_time, whose existing divisibility contract
rejects that count. Make the future18route explicitly record/pass252instead;
legacy20and8routes retain240. No padding, partial blocks, exception fallback,
PDE/train/checkpoint change or edited historical owner journal. Actual252probe
execution validates the previously rejected route. README records the corrected
operational count and qualified endpoint comparison. Relation:
channel-cold20k-and-four-pino-setups.

## 2026-11-03 — User promotes the qualified36/18cold20k channel result

User explicitly requests SOTA/default promotion and README/image updates.
Switch only the canonical default alias to the existing completed36-time,
18-block20k preset with the measured LR1e-3->1e-5schedule. Keep192width/B8/SOAP/
FP32/ordinary/integral/JVP/rolling physics and all historical presets intact.
Select the actual20k final checkpoint and all three predeclared reserved cases
for the existing centralized README image; update direct-path provenance and
selected artifact metadata. Do not rank-pick cases or use the unsaved18kminimum.
Preserve the finite-cohort/mixed-per-case result and historical10k comparison;
promotion reflects the user's selected tradeoff, not uniform improvement or
cross-seed validation. Training/reference arrays and old snapshots retain
their paths. No new training, FEM, raw-artifact Git import, cleanup, commit or
push is authorized. Relation: channel-20k-sota-promotion.

## 2026-11-03 — Publish the completed20k SOTA and outstanding supporting work

User explicitly authorizes commit and push in the current turn. Include the
related36/18execution/config/guard work, recorded finite validation and final
20kpromotion, README/provenance and single curated channel PNG. No raw arrays,
weights/logs/full galleries or unrelated file is in scope. Preserve historical
run records/default controls. Follow devcommit->mainregularmerge->origin/main
push; dev remains local, no history rewrite. Verify remote main and publish a
small memory closeout after the payload, preserving actual commit identities
without claiming a self-referential hash. Relation: channel-20k-sota-publication.

## 2026-11-03 — Preserve verified20k payload publication in the memory closeout

Payload c11a172was regular-merged as ece0130and origin/main independently
verified at that exact merge. Archive the completed payload task and publish
the compact receipt/dashboard through the same authorized dev/main workflow;
keep the payload hashes explicit and final memory-commit identity observable
from Git rather than self-referential document content. No numerical source,
training, FEM, cleanup or dev push is added. Relation:
channel-20k-sota-publication.


## 2026-11-05 — Recommend boundary-driven twins as a visual mechanics alternative

User reopens the deferred elastic-example discussion, requesting classic,
visually distinctive phase-field/displacement cases rather than execution.
Primary sources support localized displacement-driven martensitic variant
turning and pressure-driven interacting twins; pure ferroelastic switching
provides a smaller-strain alternative. Prefer this family for future boundary
conditioning, while keeping chemoelastic stripes and fracture as alternatives.
Distinguish finite-strain martensite from linear-elastic ferroelastic domains;
do not promise the former's complex patterns from the latter or from arbitrary
uniform loading. Fix initial seeds and ramp if the input is only a spatial
boundary profile. Rejected: merely relabeling the precipitate CH model, claiming
an idealized imposed indentation solves contact, or starting simulations without
candidate/model selection. Existing fracture-project separation and all SOTA
defaults remain intact. Relation: mechanical-phase-morphology-candidates.


## 2026-11-05 — Draw a shared-initial-state twin concept illustration

The user requests a schematic, so illustrate one common initial two-variant
microstructure and three boundary displacement profiles (centered, offset,
double-lobed). Use the same support/reference geometry, explicitly distinguish
displacement from traction and label later shapes as hypothetical. Built-in
imagegen provides a preview illustration; no solved phase/stress field, numeric
time, guaranteed morphology or calibrated crystal orientation is claimed.
Reject presenting generated graphics as PINO/FEM results. Relation:
twin-boundary-concept-sketch.


## 2026-11-05 — Explain a small-strain two-variant mechanics reduction

User asks for governing equations and complexity. Present an explicit
isothermal, quasistatic two-existing-variant Allen--Cahn/elasticity energy with
constant stiffness, double well and cubic eigenstrain interpolation. Independently
check the positive stress-driving term in phase evolution and boundary-work
energy balance. Distinguish this proposed reduction from full finite-strain
martensite, phase creation and guaranteed branching. Whole-top displacement
profiles constrain zero-profile segments; they do not solve indenter contact.
Fixed mixed-domain IC and fixed ramp are suitable for a spatial-boundary-function
operator. Reject adding a phase-mass constraint, hard-zero displacement IC,
automatic mechanical Neumann claims or implementation without physical choices.
Relation: twin-model-equations.


## 2026-11-05 — Frame the next mechanics operator as a loaded evolving cell

User seeks a fine-scale phase-field operator suited future multiscale mechanics,
without full FE2 now. Recommend fixed periodic polycrystal/initial orientations
with macrostrain-history loading as a genuinely new candidate; compare elastic
inhomogeneous rafting and composite microdamage. Use macro affine displacement
plus periodic fluctuations and averaged stress, retaining phase history and
mechanical Hill--Mandel power. Do not equate that power with stored energy only,
call arbitrary boundary curves first-order homogenization, or label a small
illustrative cell statistically representative without checks. Independent
constant-C/linear-eigenstrain CH audit shows both morphology and mean-stress
insensitivity can make an otherwise plausible load-conditioned example trivial;
require a physically justified coupling. No model/parameter selected, fracture
project crossed, code written, simulation run or Git operation. Relation:
phasefield-rve-operator-candidates.


## 2026-11-05 — Illustrate the macrostrain-conditioned polycrystal cell

User requests a schematic while discussing RVE candidates. Show a conceptual
macro loading source, one fixed initial grain pattern and three strain loading
families feeding a cell operator, with microscopic fields and averaged stress
as outputs. Evolved grain patterns are hypothetical; no fake stress curves,
numerical values, predicted material-specific texture or full FE2 implementation.
Colors encode fixed orientations and growth changes occupied regions, rather
than claiming grains rotate or transform into new phases. Preview-only built-in
imagegen; no numerical work or Git history change. Relation:
polycrystal-rve-concept-sketch.

## 2026-11-05 — Separate interface physics from multiscale coupling architecture

User asks to understand grain-boundary multiscale using familiar corrosion and
fracture mechanics. Explain the physical interfaces first: orientation-domain
migration within intact solid, metal dissolution into an environment, and loss
of mechanical connectivity through fracture. Grain growth is not elastic
elongation, crystal rotation or necessarily a change of thermodynamic phase.
Separate this classification from RVE homogenization versus local submodeling;
either physical mechanism can participate in either architecture when its
assumptions hold. Explain macrostrain/history to averaged-stress feedback and
why localized cracks and environmental boundaries complicate a bulk RVE.
Do not imply ordinary loading always gives mobile grain boundaries, that
corrosion kinetics depend only on stress, or that a polycrystal computation
automatically constitutes a multiscale model. The user's existing mechanisms
remain suitable for a fine-scale operator; no requirement to adopt grain
physics, numerical implementation or Git operation. Relation:
multiscale-interface-distinction.

## 2026-11-05 — Distinguish quasistatic mechanics from grain migration kinetics

Clarify the proposed small-strain elastic/Allen-Cahn model as instantaneous
mechanical equilibrium coupled to time-dependent microstructure. With a frozen
grain structure, a linear elastic target load can be solved directly; holding
the boundary input still requires evolving the phase and re-equilibrating
mechanics. Load-and-hold idealizes a mechanically equilibrated loading transient
short relative to migration, not a literal inertial impact. Distinguish imposed
strain from imposed stress, finite ramp histories from numerical increments,
and physical evolution from a space-time PINO training strategy. A single
energy minimization is not a finite-time migration solution. No loading or
material parameters chosen, code run or Git operation. Relation:
grain-migration-time-loading.

## 2026-11-05 — Prefer initial microstructure for morphology-rich grain operators

Compare the user's explicit temperature input with initial grain distributions.
Both are physically meaningful: uniform temperature/history describes thermal
processing or a macro thermal condition; initial grain geometry and orientations
describe material state/variability. For the user's desired distinct morphologies,
recommend initial-state conditioning first with fixed temperature and a prescribed
mechanical protocol, pending physical-model selection. Under identical initial
state, time-independent mechanical boundaries, temperature-independent energy
and elasticity, and one common positive thermal mobility multiplier, temperature
is exactly a time reparameterization. Do not generalize this to different grain
activation energies, thermal strain/stiffness/energy changes or fixed physical
time ramps. Mean temperature does not determine a nonuniform thermal field.
Reject calling temperature unphysical, promising morphology yields large average
stress differences, or interpreting this discussion as implementation approval.
Relation: grain-temperature-versus-initial.

## 2026-11-05 — Redirect to continuum two-phase interfaces with linear elasticity

User explicitly rejects crystal/grain emphasis and asks for larger-scale moving
two-phase interfaces with simple elasticity. Prefer classic ATG stress-driven
solid/external-phase surface instability as a new visual candidate, and compare
mechanically assisted dissolution/corrosion and chemoelastic two-composition
fronts. ATG supports quasistatic Hooke elasticity with genuine phase/mass-transfer
surface migration; do not confuse it with elastic buckling or arbitrary large
deformation. A fixed-temperature pressure reservoir and interface-controlled
kinetics can omit NS/thermal transport; surface diffusion and diffusion-limited
dissolution are distinct, more involved models. Keep boundaries and small-strain
limits explicit, including loss of shear rigidity outside the solid, and do not
promise late crack branching. Physical length/time scales remain material- and
load-dependent. Recommendations only; prior precipitate implementation remains
deferred and no new numerical work or Git operation is authorized. Relation:
twophase-linear-elastic-candidates.

## 2026-11-05 — Illustrate ATG load-and-hold interface evolution

User requests the schematic after the ATG proposal. Generate one conceptual
solid/melt setup and one loading sample at three qualitative stages, with
outward displacement arrows only on the solid and a fixed-temperature/pressure
melt reservoir. Distinguish surface-energy smoothing from possible elastic
destabilization and actual phase migration from stretching/buckling. No fake
time, stress map, accuracy value, solid-volume conservation or late fracture
claim. Mark boundary displacement as a possible operator input, without
pretending the time panels are different input samples. Built-in imagegen
preview only; do not import into repository assets, implement or run a solver.
Relation: atg-interface-concept-sketch.

## 2026-11-05 — Separate ATG depth changes from morphology diversity

Uniform load amplitude can look like a depth/rate change for a single initial
mode during linear growth, but the classic elastic and capillary terms have
different wave-number dependence: amplitude also changes wavelength selection
when multiple modes are available. Smooth outer displacement profiles may bias
groove competition by changing interfacial stress, provided their spatial
differences reach the interface through elastic equilibrium. Treat this as an
untested finite-domain inference, not as a simulated result or a pointwise
boundary-to-groove map. Reject guaranteed distinct topology, final groove counts
or impressive shapes from arbitrary random boundary noise. Recommend a fixed
weakly multimode initial field and a few low-frequency load contrasts for later
feasibility checks; no implementation or Git operation selected. Relation:
atg-boundary-morphology.

## 2026-11-05 — Prefer physical two-fluid interfaces around fixed obstacles

User proposes a cylinder-flow-like geometry-conditioned phase-field example.
Recommend droplet deflection/deformation around one or two fixed smooth posts,
then test possible geometry-dependent splitting; porous two-fluid displacement
is a richer extension. Phase field represents immiscible fluids with capillary
feedback, while solid obstacles remain separate domain geometry. Keep flow,
initial droplet and material/wetting conditions fixed when sampling geometry.
Experimental pillar breakup and published NS--CH/phase-field obstacle models
support feasibility, not a predicted outcome for untested 2D parameters. Reject
using a static solid mask alone as the phase-field evolution or requiring vortex
shedding for interesting morphologies. Current channel hard velocity lifting
cannot transfer unchanged to internal holes; wetting, no-slip/appropriate slip,
thin-film resolution and obstacle-aware nonlocal neighborhoods need validation.
No implementation, solver run or Git operation is selected. Relation:
obstacle-two-phase-candidates.

## 2026-11-05 — Distinguish material kinetics from inert corrosion obstacles

User supplies Mai et al2016 and proposes heterogeneous pitting based on Figures8
and9. Read the attachment and images: Figure8 assumes noncorrodible SiC particles
in aluminum, while Figure9 varies scalar interface kinetics across a fixed grain
map; no grain migration is solved. Recommend positive finite-contrast material
kinetics maps as the simpler initial operator input, with strictly inert particles
as a separately qualified extension. Figure9's activation-controlled regime is
essential; diffusion-limited settings can suppress sensitivity to kinetics.
Preserve fixed IC/geometry/driving when testing material conditioning. Existing
patch encoder and shared coordinate/time queries can consume material images.
Reject equating L=0 with impermeability, copying undocumented particle BCs from
the figure, or treating variable diffusivity times a Laplacian as conservative
flux. Current pitting outer BCs differ from the paper and need explicit matching.
This is feasibility advice only: no code, simulation or Git operation authorized.
Relation: heterogeneous-pitting-candidate.

## 2026-11-05 — Start a separate activation-controlled material-map PINO

User explicitly authorizes the first trial and names the regime 活化控制.
Implement heterogeneous_corrosion2d without changing the four established PINO
defaults. Hold the initial pit, exterior domain and opening/closed-wall boundary
conditions fixed; sample smooth positive finite-contrast kinetic maps. Multiply
the entire existing KKS AC driving force by the local kinetics, with constant
conservative CH transport. Use material-image conditioning and shared coordinate
queries, nonlocal spatial derivatives and time JVP, with no evolved reference
labels in training. Independently qualify reaction/transport sensitivity and
local/nonlocal discretizations before interpreting training results. Strictly
inert inclusions, evolving grains, electrochemical-potential equations and
mechanics remain outside this pilot. Artifact paths are explicit and no existing
logs/weights are deleted; no Git history operation was requested. Relation:
heterogeneous-corrosion-pilot.

## 2026-11-05 — Qualify the activation regime before neural training

Choose dimensionless KKS nCH80, nAC2=4, nAC3=4/(2*30^2), nAC1=4*2A/w and
positive kappa1..3. Independent local FV solutions show D-doubling changes
dissolution area advance0.76–3.32%, whereas kappa1->3 produces substantially
larger pits. This supports activation-dominated dynamics without assuming
instantaneous diffusion. Four held-out native/local phase discrepancies are
0.27–0.55% pooled; one161x97 local refinement changes phase0.11% pooled.
Keep evaluation fields entirely outside physics training. Reject claiming exact
paper calibration, a local FEM reference, or impermeable inert particles.
Use exact shared host coordinates for IC generation and FP32 only for production
graph construction; an earlier reference bank that failed strict IC validation
was preserved and superseded before training. Relation: heterogeneous-corrosion-pilot.

## 2026-11-05 — Strengthen spatial kinetics while retaining the mild pilot

The user accepts the first fields but requests greater lateral asymmetry.
CPU screening supports kappa0.5..4 with spatial Gaussian coefficient std1.3
and the latent constant coefficient fixed0. This increases measured lateral
dissolution-centroid shifts while keeping total pit areas more comparable.
Use an explicit per-coefficient Gaussian scale vector; keep the existing
scalar-scale configuration and original run intact. Fixing latent mean does
not strictly fix the nonlinear physical kappa mean. Reject adding pit-aware
left/right forcing or inert particles, and avoid the0.5..5 trial that brings
some pits too close to other walls. Qualify and cold-train the stronger prior
with the same physics/network/optimizer before reporting its learned accuracy.
Relation: heterogeneous-corrosion-pilot.

## 2026-11-05 — Address stronger-prior underfitting without changing physics

The stronger same-width64 cold5000 endpoint has native mean phase5.49% and
terminal9.84%; material-centered error67.5%terminal reveals inaccurate input
response despite a visually plausible mean asymmetry. Preserve this control.
Run an explicit width96/spatialfeatures48 cold10000 preset with LR decay every
2000 updates, leaving material prior, PDE, spatial sampling, losses and Adam
unchanged. This capacity/budget trial is a general optimization change, not
reference supervision or a hand-designed output shape. Do not claim the
contributions of width and budget are separately identified. Relation:
heterogeneous-corrosion-pilot.

## 2026-11-05 — Retain both qualified material priors and the fixed10000 endpoint

The stronger width96 cold10000 run completes with mean native/local phase
0.865%/1.227% on the same four held-out materials; endpoint phase1.306%/2.086%.
Reference/PINO mean mirror asymmetry15.08%/14.96% and centered response error8.31%
terminal support accurate stronger asymmetry. Keep the fixed-budget endpoint
rather than selecting the lower9750 evaluation. Preserve mild and stronger5k
controls, explicit presets and all external artifacts. Do not infer population
accuracy, separate capacity effects or SOTA promotion from this small cohort.
Full-grid diagnostics retain large t0 and localized boundary CH residuals as
follow-up work despite low phase errors. Eleven focused tests plus independent
solver/reference and production-run checks support closing this first trial.
No commit, push, deletion or main-example default change. Relation:
heterogeneous-corrosion-pilot.

## 2026-11-05 — Compare stronger material PINO against local spatial AD

User requests accuracy/time comparison with local reference for both methods.
Use the successful width96/10000 stronger prior and replay its cold initial
weights, optimizer, material/time draws and core/IC locations. Local AD uses
physical phase/q Laplacians, time JVP and explicit zero normal phase/q gradients
outside the mouth; finite-horizon graph closure remains distinct. Preserve
all prior settings/runs, compare fixed-budget endpoints and separate compilation
from steady updates. Do not treat the reference as training labels or assume
matching derivative backends removes their different boundary enforcement.
Relation: heterogeneous-corrosion-local-ad.

## 2026-11-05 — Test nonlocal SOAP before the local-AD control

User questions the pilot's Adam choice and explicitly asks for nonlocal+SOAP
first, then local AD. Retain the Adam result; its selection was an initial
implementation choice, not evidence of optimizer superiority. Use the existing
shared SOAP factory with explicit b1=.95,b2=.9,frequency10,maxdim256 and no1D
preconditioning, preserving network, initial model, input draws, LR schedule
and10000-update budget. SOAP gets a fresh optimizer state; Adam moments cannot
be reused. Follow with matching local AD+SOAP, including its explicit natural
boundary costs. Do not silently replace established example defaults or select
checkpoints using held-out errors. Relation: heterogeneous-corrosion-local-ad.

## 2026-11-06 — Diagnose SOAP saturation and isolate a lower learning rate

The matched nonlocal SOAP1e-3 trial predicts an erroneous rapid transition to
phi=0. Independent CPU inspection of the5000 checkpoint confirms bounded-output
saturation, rather than a reference/metric loading problem: on15 points of one
held-out map, t=.001 phase is below.00023 and fromt=.01 phase/time derivative
are exact FP32zero. At t0 the initial field is approximately fitted but its
physical time derivative reaches-3279. Original AC loss then vanishes; weights
cannot recover a zero mapping gradient. Preserve this negative control. Add a
declared3e-4 initial-LR SOAP control with unchanged schedule, budget, model,
sampling and losses; no hidden switch to another residual or initial constraint.
User allows concurrent runs; record overlaps and use uncontended timing windows,
never rank raw concurrent total times as isolated performance. Relation:
heterogeneous-corrosion-local-ad.

## 2026-11-06 — Retain Adam and report the matched local-AD tradeoff

All four new10000-update controls and55 saved-checkpoint evaluations complete.
Against one independent local FV bank, nonlocal/Adam gives mean phase1.2269%
pooled/2.0861%terminal; local AD/Adam gives.8721%/1.5164%, improving three of four
materials. Warm steps are14.60/17.92ms; active peaks3.93/3.02GiB. Local AD adds
two explicit length-weighted no-flux losses and requires nohalo. This is a
complete-method comparison, not a pure interior-operator ablation. The fixed
10000endpoint, one matched initialization and four-map cohort do not establish
a cross-seed ranking; at9000 the phase errors are very close. Nonlocal errors
include its discrepancy from the local reference.

Both SOAP1e-3 controls collapse to nearly100%terminal error; nonlocal SOAP3e-4
avoids full saturation but remains22.67%pooled/28.55%terminal, with bulk phase
near the non-pure stationary reaction root. Preserve these negative controls
and existing Adam presets. Do not promote SOAP or silently replace residuals,
ICs or reference targets. User-authorized concurrent runs speed experimentation
but contaminate some wall timings; retain overlap receipts and compare clean
Adam warm windows. No Git history operation or artifact deletion was performed.
Relation: heterogeneous-corrosion-local-ad.

## 2026-11-06 — Distinguish inert particles from porous or reactive inclusions

User accepts retaining the current comparison and asks whether noncorroding
ceramic particles can become excluded parameterized geometry with Neumann walls.
Recommend that interpretation only under explicit fixed-particle, impermeable,
no-surface-reaction assumptions. In current KKS transport, no flux is normal
derivative of q zero; homogeneous phase Neumann additionally selects a neutral
wall energy. Section4.3/Figure8 of Mai et al.2016 specifies noncorrodible particles
but not their numerical interior/interface treatment; do not present our choice
as a recovered implementation. Reject L=0 alone as impermeability, an electrolyte
cavity interpretation, and endpoint-only nonlocal masks that bridge particles.
Geometry point tokens and sample-dependent operators are a plausible next pilot,
with boundary consistency independently validated before training. This is
conceptual advice only; retain all results and defaults, no new solve or Git
operation. Relation: inert-particle-corrosion-geometry.

## 2026-11-06 — Reuse the confined-CH boundary mechanism with a bounded claim

User identifies confined_ch2d as the analogy for ceramic-particle geometry.
Its visible symmetric pair operator already embeds closed-wall exchange and
omits separate Neumann losses; the existing local-AD comparison adds two wall
normal penalties. This supports a boundary-training advantage over the current
strong-form AD route, not exact pointwise local Neumann at finite horizon or
an exclusive advantage over FEM/FV/weak PINNs. Preserve geometry preprocessing,
physical quadrature and blocked cross-particle interactions; encoder boundary
tokens may still be required. Reuse the mechanism with corrosion phase/q laws,
not the closed-CH constant-mass projection, because corrosion has a reservoir
opening. No implementation, training or Git operation is requested. Relation:
nonlocal-internal-wall-advantage.

## 2026-11-06 — Clarify retained KKS algebra and relaxed concentration bounds

Read-only audit confirms heterogeneous_corrosion2d uses bounded phase and
unrestricted scaled liquid concentration, reconstructing total concentration
with the KKS mixture. It does not call the legacy kks_constraint, which also
bounded liquid concentration and forced q<=0 for cSe=1. Current mapping matches
the electropolish PINO, retains KKS thermodynamics without an extra KKS loss,
and leaves IC/mouth conditions soft. Do not describe this as either removing
KKS physics or retaining all old concentration bounds. No new bounded-map
ablation or advantage is established for the material pilot. No implementation,
training or Git action. Relation: heterogeneous-kks-constraint.

## 2026-11-06 — Publish the material-conditioned corrosion pilot before geometry work

User authorizes a documented example with setup/evolution figures, commit and
push, then smooth irregular ceramic-particle geometry previews. Preserve the
successful nonlocal Adam10000 result, existing defaults and all optimizer/AD
controls. Curate four held-out material trajectories with the common local FV
reference, plus a known-input-only SVG matching the existing repository style.
Keep direct provenance and strict small-asset budgets; no weights/raw fields
enter Git. Explicitly record that10k is not established as fully converged;
future budget/LR/hyperparameter optimization is TODO, not an experiment now.
Publish source/tests and linked lightweight task records on dev, merge normally
into main and push only main. Start new geometry code only after publication.
Relation: heterogeneous-publication-and-particle-preview.

## 2026-11-06 — Start smooth random aggregate inputs after verified publication

The material-conditioned corrosion publication is complete (main c12b8c3,
remote verified). Begin a separate particle_corrosion2d geometry-only preview.
Hold the outer rectangle, initial pit and proposed homogeneous matrix kinetics
fixed; randomize six inert-particle positions, sizes, aspect ratios, rotations
and low-mode smooth radial contours. Positive radial functions and invertible
elliptic transforms avoid self-intersection; explicit curvature/clearance
rejection avoids sharp tips and narrow passages. Actual geometric inputs and
compact direct parameters are saved before any evolution. Reject presenting
these as solved fields or inheriting the old grid/interface/horizon accuracy
without qualification. No new training, reference solve or second publication
is part of this preview stage. Relation: heterogeneous-publication-and-particle-preview.

## 2026-11-06 — Extend particle inputs into a qualified corrosion operator

The active user goal now requests complete physics-only geometry-conditioned
corrosion training, aiming at1% relativeL2 with3--5% fallback after repeated
attempts, plus matched localAD accuracy/timing. Retain the accepted six smooth
inert-particle prior and homogeneous matrix kinetics. Start with kappa2 and the
existing KKS equations/scales, not reference-derived forcing or closed-system
mass projection. A conforming polygonal P1 FEM with lumped physical mass is the
independent local reference; a symmetric visible-pair regional integral operator
is the native nonlocal baseline. Use the same particle polygons in both and
qualify mesh/horizon effects separately before interpreting neural errors.
Geometry conditioning reuses general heterogeneous point attention, with
separate domain/function and boundary/normal streams and coordinate-only queries.
No specialized distance attention or evolved reference field enters training.
Original residuals, soft IC/mouth conditions, timeJVP and Adam are the initial
baseline; the previous material-case SOAP failures do not justify changing the
physical problem. LocalAD adds explicit no-flux wall losses, so comparison is
of complete methods. Fixed-shape core+halo payloads include physical quadrature
and explicit overflow checks. Relation: particle-corrosion-pino.

## 2026-11-06 — Qualify particle references before choosing the first horizon

The first conforming P1 reference is time-converged to approximately1e-8 in
relative phase; h.015/poly128 versus h.01/poly256 changes pooled/terminal phase
.208/.388%. Use the finer local mesh as common evaluation target. On the same
coarse physical nodes, native integral delta.035 versus refined local gives
1.115/2.163% phase under physical-space/trapezoidal-time weighting; delta.026
reduces this to.945/1.865%, with lower cost. Select delta.026 for the first
training bank and preserve both direct controls. This is a one-geometry choice,
not a universal optimal horizon or a proved hard accuracy floor; smaller horizon
also increases irregular-grid first-moment quadrature noise. Replay the same
64 known geometries/core draws when rebuilding the operator inputs. Reserve
eight fresh geometries before training for a later independent cohort check.
Relation: particle-corrosion-pino.

## 2026-11-06 — Increase particle interactions at the user's request

Before the first neural training, the user finds differences between the six
particle reference geometries too mild and asks for somewhat more particles or
closer placement. Change only the geometry prior to eight particles, with at
least four wall contours within.12of the initial pit (previously six, at least
two within.22). Keep particle size/shape/clearance and all PDE parameters fixed.
Check feasibility and new direct evolutions before rebuilding the training bank.
Existing six-particle banks/references/probes remain labeled mild controls and
are not silently reused as eight-particle accuracy evidence. The original
physics-only training/error target and matched localAD comparison remain active.
Relation: particle-corrosion-pino.

## 2026-11-06 — Condition placement explicitly instead of weakening clearance

Two independent attempts at eight particles/four near the pit exhausted the
old whole-geometry rejection budget. Preserve all requested geometric bounds
and introduce explicit placement=near_first: the first four accepted particles
must meet the near-pit criterion, then place the remaining particles with the
same admissibility checks and shuffle identities. This changes the geometry
sampling distribution, not the PDE; it is documented as the new conditioned
prior, not an equivalent acceleration of the old rejection distribution.
The explicit global_rejection mode retains the old sampling procedure when
selected. Stored actual six-particle records remain usable without resampling.
No silent fallback or relaxation of physical clearances is introduced.
Relation: particle-corrosion-pino.

## 2026-11-06 — Diagnose the first particle neural plateau before enlarging the bank

The first eight-particle nonlocal width96/Adam10000 endpoint gives phase4.185%
pooled/5.396%terminal on four unseen development geometries, with concentration
5.023/6.451%. Four fixed training-geometry diagnostics give phase4.212/5.136%
and concentration5.040/6.138%; these fields were generated only after training
and never used as training targets. This small cohort shows no material
train/generalization gap. Prefer a general capacity/optimization control over
expanding the geometry bank alone: width192,96spatial frequencies,20000cold
updates with LR halving every3000steps to1e-5. Preserve all physics, loss,
sampling and point-conditioning structure. This changes capacity and budget
together and is not an isolated causal attribution to width. The original
matched width96 localAD run is already in progress; keep it for a complete
paired baseline comparison. Reserve the additional eight geometries for final
evaluation after the strategy is chosen. Relation: particle-corrosion-pino.

## 2026-11-06 — Retain the wider result and qualify a discretization refinement

Width192/Adam20000 completes at phase1.9584%pooled/3.5366%terminal and
concentration2.3670%/4.2557% on the four development geometries. The matched
width96 localAD10000 control stagnates at28.951%phase, while nonlocal gives4.185%.
Report this as failed optimization under the declared BC/loss recipe, not
inherent AD inaccuracy. Paired initial arrays/sampling/common sources are exact.

Saved-field condition-response diagnostics show inaccurate small conditional
variations, but most global error energy is mean-field bias. Actual learned
attention is selective (boundary meanKL.216 versus physical-measure weighting),
so reject a diagnosis of uniform-attention collapse. Do not redesign attention
merely from its formula. Before accepting the3%fallback, qualify a third general
control: h.015/delta.026→h.01/delta.020, retain width192/20000 and all physics,
and enlarge each geometry's core pool8→32 to improve collocation coverage.
No reference fields enter training. Run the new neural control only if its
independent native discretization check improves. Relation: particle-corrosion-pino.

## 2026-11-06 — Keep the qualified wide model after a non-improving refinement

The h.01/delta.020 direct control does not lower pooled phase error (1.1520%
versus1.1412% on the first geometry); terminalphase improves modestly2.137→2.017%.
Metrics use their respective physical quadratures, so do not infer a definite
deterioration from the small pooled difference. Do not launch a new64geometry
bank/20000training merely to claim a refinement improvement. Preserve this
negative/mixed numerical control and its explicit untrained research preset.

Choose the fixed20000 width192 endpoint for final frozen-eight-geometry
evaluation, after two cold neural budgets and independent horizon/resolution
controls. The1%target has not been achieved; the user explicitly permits3--5%
after repeated attempts. Keep the stronger8particle prior unchanged, and run a
matched cold localAD width192/20000 control. Report local optimization failure
separately from discretization and derivative correctness. No attention redesign,
reference-based correction or after-the-fact checkpoint picking is introduced.
Relation: particle-corrosion-pino.

## 2026-11-06 — Qualify the selected particle model on the frozen cohort

The predeclared eight reserved geometries give phase1.9587%pooled/3.4236%terminal,
concentration2.3510%/4.0898%, corroded5.8353%/7.5258%, and terminalIoU96.117%.
Every individual phase pooled error is1.6436--2.3047%; concentration is below2.80%.
This agrees with the four development cases and meets the permitted3%overall
fallback, not the original1%target or a3%terminal guarantee. Use the exact fixed
20000endpoint; no checkpoint chosen using reserved fields. Promote only this
nonlocal recipe through train_default.py, preserving all historical presets.

Add one compact evolutionPNG showing the first four reserved geometries with
actual localFEM contours. To accommodate a sixth example while preserving the
five existing images byte-for-byte, raise their aggregate cap from2MiBto2.5MiB;
per-file1MiB and existing five-SVG256KiB limits remain. No fields/checkpoints
enterGit. The matched wide localAD run is still required before closing the task.
Relation: particle-corrosion-pino.

## 2026-11-06 — Close the stronger ceramic-particle PINO comparison

Complete the8particle/four-near-pit problem without weakening the geometry prior.
The selected nonlocal width192/Adam20000 model satisfies the allowed3%overall
fallback on8predeclared geometries: phi1.9587%,c2.3510%; terminal3.4236/4.0898%.
The1%target is not reached. Retain the same default and frozen endpoint.

The matched localAD20000 control fails: phi97.2665%pooled/100%terminal on the
same8references, with nearlyzero phase at all saved positive times. Direct
cold-state/source/RNG/field audits pass. Report failed optimization under the
7-loss recipe; reject an inference of intrinsic AD inaccuracy or a universal
nonlocal speed/accuracy advantage. Held update medians19.69/28.52ms and total
747.92/1236.68s compare complete methods with their different wall treatments.

Full-domain residuals agree in scale with independent volume sampling, but
wall/late-time tails persist. Preserve them, concentration range excursions,
negative numerical controls and the need for additional seeds. Archive the
completed task and publish only one compact figure plus direct artifact records
in the working tree; no new Git operation or follow-on training is authorized.
Relation: particle-corrosion-pino; particle-corrosion-validation.json.

## 2026-11-06 — Clarify fixed sampling in the particle-corrosion result

The user asks whether training geometries are rolling. Actual saved source,
runtime and manifest confirm a fixed64geometry bank,8fixed core/halo pools each,
random4geometry/4pool draws and8fresh uniform times per update. The complete
random trace is generated before training; no new geometry or core set replaces
the bank during updates. Describe the1.9587%result as finite-bank training.
Do not infer that existing rolling support in other examples is enabled here,
and do not start an unrequested rolling implementation from a confirmation
question. Relation: particle-sampling-clarification.

## 2026-11-06 — Add independent geometry and spatial rolling to particle corrosion

The user explicitly requests rolling random geometries and core/halo samples.
Use deterministic FIFO background CPU known-input production with a64slot pool,
independent geometry and spatial refresh schedules, fixed padded payloads and
complete visible halos. Retained geometries also receive fresh mass-proportional
core sets and initial-condition points. Worker completion order cannot select
training inputs; overlap events install one internally consistent slot payload.
No PDE/reference trajectories are generated in the producer.

Keep the8particle prior, width192, Adam20k and losses unchanged. Match the old
cold arrays and slot/pool/time draws using an explicit sampling-control route.
Safe rolling padding3072/64 differs from old2560/48; record that execution-shape
change instead of claiming a derivative-only or perfectly isolated sampling
ablation. Preserve fixed presets/fields. Reuse development4 and previous8cases
for comparison, exclude all12from training, and disclose prior inspection.
Relation: particle-corrosion-online.

## 2026-11-06 — Treat inadmissible online geometries as normal rejection sampling

The first rolling run stopped before update15751 because coarse candidate
curvature passed while refined curvature failed the unchanged0.015limit.
The user explicitly requires invalid geometries to be regenerated, not to stop
training. Apply both existing resolutions during candidate admission and the
existing refinement checks on complete layouts. Record rejection reasons and
counts. Exhausting a bounded layout-search budget raises a dedicated sampling
exception; the background producer continues with the same RNG stream and
reports each retry. Unexpected numerical/programming exceptions still propagate.
Do not weaken clearances, switch seeds, reuse old inputs silently, or catch all
ValueErrors. Old fixed inputs remain byte-identical; source comparison explicitly
allows only the documented sampler/retry instrumentation repair. Preserve the
interrupted run and restart cold because its intermediate weights do not contain
the optimizer state. Relation: particle-corrosion-online.

## 2026-11-06 — Validate and select rolling particle inputs as the requested default

Repaired cold20000 run02 completes with316new geometries and1520independent
spatial refreshes; its original failing draw251 rejects one refined candidate
and installs normally. All20kconsumed identities replay, all64final slots rebuild
exactly, and development/reused evaluation geometries remain excluded. The
same8localFEM comparisons give phase1.9827%pooled/3.1209%terminal and concentration
2.3964%/3.7405%; fixed-bank values remain1.9587%/3.4236% and2.3510%/4.0898%.
Select train_online through train_default to satisfy the user's continuously
refreshed input strategy. Do not call this uniformly better accuracy: pooled
errors are slightly higher, terminal errors lower, from one paired initialization
and an already-inspected cohort. Preserve train_wide, old fixed-bank metrics,
image and lowest-pooled-error record.

Total training959.04s versus fixed747.92s; held update22.56ms versus19.69ms.
Online overhead164.31s includes158.82sFIFO wait, so do not add them again.
Padding3072/64 versus2560/48 and the declared sampler-admission repair limit
strict sampling-only attribution. No extra training, new FEM trajectories,
Git changes or artifact deletion are implied. Relation: particle-corrosion-online.

## 2026-11-06 — Compare whole-mesh PDE quadrature with rolling core/halo sampling

The user requests a full-grid experiment next. Hold rolling geometries,
model/optimizer/losses, IC/BC input draws and time draws fixed; replace only the
sampled PDE mean by all non-mouth mesh rows weighted by physical lumped volumes.
All mesh nodes remain available as nonlocal neighbors. Geometry-specific mesh
sizes use explicit zero-weight padding, never truncated neighborhoods. Store
the complete graph once per geometry, not eight identical core-pool copies.
Preserve core-pool RNG draws as unused provenance to avoid shifting time draws.
Qualify full-shape memory/throughput before a matched cold20k run. Do not
interpret this as changing the reference or enabling supervised training.
Relation: particle-corrosion-full-grid.


## 2026-11-06 — Record the full-grid comparison without changing the default

Matched cold20kfull-grid training gives phase1.7451%pooled/2.8658%terminal on
the same8reusedlocalFEM geometries, versus core/halo1.9827%/3.1209%. All8pooled
and7terminal cases improve. The full discrete volume-weighted objective uses
every non-mouth node and retains mouth predictions as neighbors; it does not
change the physical model or soft boundary enforcement. Actual cold states,
geometry/IC/time traces and initial/final conditioning arrays match, and all
128initial/final full graphs pass independent CSR/volume/masking checks.

Whole-run cost1065.80s versus959.04s rises11.13%, while held updates32.53ms
versus22.56ms rise44.16%. Producer waiting falls25.54s versus158.82s, so total
time alone is not a kernel-speed comparison. Full activepeak7.18GiB fits5090.
Keep the existing rolling core/halo default because the user requested testing,
not selection. Document full-grid's lower measured error alongside its higher
per-update and memory cost; preserve historical selected records and qualify
their scope rather than calling the older core result universally best.
No further optimization, new reference trajectory, Git action or cleanup follows.
Relation: particle-corrosion-full-grid.

## 2026-11-06 — Publish particle geometry setup and default-model evolution

The user considers the full-grid/core-halo difference modest and requests
documentation, a setup diagram, multi-sample evolution and commit/push. Preserve
the rolling core/halo default and exact measured comparisons. Replace the one
curated particle evolution PNG with the current default's first four reused
comparison geometries, retaining the same actual snapshot times and localFEM
interface overlays. Keep full-grid fields externally linked. Add one portable
code-native setup SVG with accepted known geometry/IC/BC inputs and no invented
evolved physics. Preserve all other curated images and the existing size caps;
six SVGs can fit the same256KiB combined budget. Publish related pending example
code/tests/docs and compact assets through the authorized dev commit→main merge
→origin/main push. No new training, default change or external artifact cleanup.
Relation: particle-corrosion-publication.

## 2026-11-06 — Allow one additional compact setup SVG without changing old figures

The five existing setupSVGs already total253804bytes, leaving8340bytes of their
256KiBbudget. For the requested sixth particle diagram, raise the combined cap
to320KiB and retain all five original SVGs unchanged. The increase is64KiB;
PNG limits remain1MiBperfile/2.5MiBaggregate. Prefer truthful readable contours
and labels over squeezing a six-figure set into its earlier five-figure cap.
This routine documentation-budget adjustment implements the authorized new
diagram and introduces no raw scientific arrays or large generated outputs.
Relation: particle-corrosion-publication.

## 2026-11-06 — Distinguish the particle pilot's time and mobility from SI values

The current default, actual online run02 and reused8 FEM physics/time settings
agree: dimensionless horizon1, uniform phase-mobility multiplier2, transport80.
Inherited groups specify L0*w*T0=4 and D*T0/Lc^2=80, not a separately calibrated
time in seconds or dimensional mobility. Do not label horizon1 as1second or
kappa2 as a dimensional L. Extending time preserves the coupled coefficients;
changing only kappa changes phase-versus-transport kinetics, so these are not
exactly interchangeable. This is a verified explanation, not authorization to
modify the problem, train, or republish. Relation: particle-corrosion-time-kinetics.

## 2026-11-06 — Propose a common time scale for further corrosion at t*=1

The user wants more advanced corrosion while retaining a unit normalized time
interval. Propose scaling n_ac1,n_ac2,n_ac3,n_ch together by2, keeping kappa2
and initial/boundary/geometry definitions fixed. This implements T0_new=2*T0
and preserves relative kinetic rates and interface width. The implemented
autonomous RHS and Jacobian scale correctly for factors1.5and2. Increasing
only kappa would instead change reaction/transport competition; altering only
one AC term would change the energy ratios. These alternatives do not meet the
same time-rescaling interpretation. The factor2 case is a proposal, not a new
default, solved morphology or completed training. Relation:
particle-corrosion-faster-normalized-time.

## 2026-11-06 — Validate twice-speed references before cold retraining

The user authorizes a uniform factor2 experiment at t_max1, conditional on a
sound reference. Add separate train_speed2/reference_speed2 presets, retaining
the published default. Use the same frozen development4/reused8 geometry
cohorts, strict local FEM/BDF settings and first-case space/time refinement
before canonical cold20000 training. Preserve width192/B4/Nt8/Adam and rolling
geometry/core-halo settings. A fresh runtime seed means the eventual comparison
is not a paired-seed accuracy attribution. No solution labels enter training,
and no Git publication or deletion is part of this request. Relation:
particle-corrosion-speed2.

## 2026-11-06 — Twice-speed reference gate passed; start the approved cold run

All12same-geometry localFEM references are finite and retain valid phase ranges.
First-case mesh refinement changes phase0.12027%pooled/0.25819%terminal; temporal
differences are below5e-7percent. All8overlap trajectories verify the time-scaling
identity. Final smooth-corroded area is2.05138times the old value on average;
new coverage35.31..38.29% versus17.21..19.34% of the non-ceramic area. Curated
reference comparison visibly reaches additional particles. These checks meet
the declared gate; start canonical cold20k with the same architecture/optimizer
and new references. No implication that PINO has already converged, that phase
error will improve, or that the proposed preset is a new default. Relation:
particle-corrosion-speed2.

## 2026-11-06 — Align experimental mouth losses with the operator's Dirichlet nodes

The first speed2 cold20k fails (reused8phase42.08%pooled/65.88%terminal).
Whole-mesh diagnostics reveal a concrete boundary-sampling gap: at t=.1,
mouth quadrature max|c/cLe|=0.000734 while an actual native mouth node reaches
27.00. These nodes are excluded from PDE rows but remain operator neighbors;
the existing independent midpoint BC queries do not constrain their endpoints.
Add an explicit mesh_dirichlet mouth-loss sampling option with physical P1 edge
weights, including every operator mouth node, and zero-weight fixed padding.
Keep the encoder's known boundary tokens and the original physics/IC/five-loss
formulation. Old missing-selector configurations retain historical midpoint
behavior, explicitly validated against bank metadata. Do not silently change
the published default or erase the failed run. Test the alignment and cold-train
the corrected speed2 experiment, as part of making the authorized case work.
This addresses an observed boundary inconsistency; early-time interface
residuals are also large, so successful convergence is not assumed. Relation:
particle-corrosion-speed2.

## 2026-11-06 — Retain qualified speed2 references and failed PINO controls

The corrected second cold20k finishes all online/evaluation audits but still
has reused8phase41.2232%pooled/63.2892%terminal, versus42.0821%/65.8807% for
the first trial. Actual mouth-node concentration error at t=.1 falls from
27.0015 to0.0016764 in c/cLe units, confirming the intended sampling repair;
large early interface AC and concentration PDE residuals remain. Do not promote
either trial, blame the independently qualified reference, or attribute the
small accuracy change solely to boundary handling across fresh seeds. Preserve
the original1x default and both negative trials. The authorized reference-first
experiment is complete; further loss/causal/IC optimization is untested and not
queued. Reject continuing an open-ended series without first reporting these
results. Relation: particle-corrosion-speed2.

## 2026-11-06 — Audit early shrinkage and test32random times per update

The user now requests a closer boundary audit and at least16randomly changed
times per step. Existing8times already change every step, use physical-time
JVP and share one time vector across geometry samples. Adopt a separate Nt32
preset inheriting the speed2/operator-node BC recipe; preserve all other model,
loss, optimizer and reference settings. Profile finite gradients/memory before
launching canonical cold20k and automatic final audits. Fresh initialization is
recorded, so this tests practical convergence rather than isolating time-count
causality. No default promotion or reinterpretation of raw-L1 losses as melting
Jacobian-preconditioned losses. Relation: particle-corrosion-time32-diagnosis.

## 2026-11-06 — Increasing random times alone does not repair accelerated corrosion

The Nt32cold20k run finishes all five stages with reused8phase41.2407%pooled/
63.2984%terminal, essentially the same as the Nt8node-mouth result41.2232%/
63.2892%. Actual-node BCs remain small while early interface AC/CH residuals
remain large; the independent direct nonlocal early trajectory expands normally.
Record this negative result and retain the1xdefault. Do not claim that temporal
sampling never matters, infer isolated Nt causality across fresh seeds, or
automatically repeat training without a scoped change to address convergence.
This completes the boundary/time-count diagnostic. Relation:
particle-corrosion-time32-diagnosis.

## 2026-11-06 — Separate valid time rescaling from dimensional calibration

The dimensional audit confirms particle speed2 doubles all effective PDE
coefficients, including kappa consistently, and the production residual/RHS/
Jacobian satisfy the2xidentity. However, original particle groups cannot be
obtained from the complete electropolish material tuple by any length/time
choice: effectiveN_AC3/N_CH=L*alpha/D differs by545.2941. Holding electro
A,omega,alpha,D yields Lc51.3179um,Tc247.861s and actual matrixL1.83387e-9;
speed2 hasTc495.722s with the same mobility. These are conditional interpretations,
not a claim of identical material properties or the original assigned SI units.
Preserve existing dimensionless pilot/results. Any future calibrated preset
should specify physical parameters and scales first and derive all groups and
interface width together, counting kappa once. Do not label an AC-only time
as a complete mapping, or use this mismatch alone to explain neural collapse.
Relation: particle-corrosion-dimensional-audit.

## 2026-11-06 — Correct KKS README units without changing numerical parameters

The stated volumetric free energy requires A,omega in J/m^3,alpha in J/m,
and actual Allen-Cahn mobilityL in m^3/(J*s). Old corrosion/electropolish README
tables incorrectly included /s in the energy densities and used m/(J*s) forL.
Correct those text labels and call A the chemical-energy coefficient. The
implemented PDE and existing coefficient values are unchanged; solver-config
comments already use energy-density units. The independent SI residual check
agrees with particle production residuals to1.1e-14. Relation:
particle-corrosion-dimensional-audit.

## 2026-11-06 — Implement a dimensional-first particle-material candidate

The user authorizes matching electropolish constants with a modest mobility
increase and adapting geometry/scales, then fresh reference and training.
Initial candidate uses actualL2e-6 (2xelectropolish), D8.5e-10,A5.35e7,
alpha2.575e-5,omega1.76e7,Lc50um and50x30um geometry with a6um pit.
Derive all rates and interfacek29.22959 together. Store SI inputs and a checked
derived cache; stale rates/widths, incomplete SI fields and mismatched reference
units fail explicitly. Keep historical dimensionless paths readable. In the SI
path kappa=1 because physical.L is already the actual mobility. Nt32/node-mouth/
rolling inputs are retained. Reference screening will select physical duration
before training; no assumption that the preliminary1s candidate is optimal.
Relation: particle-corrosion-physical-pilot.

## 2026-11-06 — Select five physical seconds after local-reference screening

At actualL2e-6 and Lc50um, the first reused geometry's local reference expands
monotonically: smooth corrosion fraction4.8043%initial,12.3933%at2s,
21.4433%at5s. The5s interface reaches several ceramics without consuming the
domain. Set Tc5s, matching electropolish's duration, and derive groups
Nch1.7,N1=1070,N2=176,N3=.103; kappa remains1. The physical10–90%width
is3.75857um, not an independently fitted IC parameter. Reject the preliminary
1s horizon because it produces little interaction. Run fresh local references,
space/time qualification, direct native check and cold20k; previous1x/speed2
fields belong to another material regime. Relation: particle-corrosion-physical-pilot.

## 2026-11-06 — Qualify physical references and disclose larger native discrepancy

The5s SI first-case local mesh refinement gives phase0.18510%pooled/0.22273%
terminal; tighter/half-step time integration changes phase by less than7e-7%.
All8reused geometries expand and retain exact reservoir data; all64initial
geometry identities replay and new inputs contain no evolved fields. On the
same h.01/256-contour reference mesh, direct regional nonlocal evolution with
delta.026 differs from localFEM by7.2966%phase pooled/9.1114%terminal. This is
larger than the old material regime and must not be mistaken for PINO error.
Proceed with the requested cold20k to measure the unchanged neural scheme on
the new physics; do not silently tune the horizon, relabel native as local,
or promise a sub-percent total error. This first native check is on a denser
mesh than training and is not an exact training-discretization error floor.
Relation: particle-corrosion-physical-pilot.

## 2026-11-06 — Preserve physical20k nonconvergence and separate strategy differences

All five physical-pilot owner stages finish successfully, but final8localFEM
phase35.4226%pooled/46.8794%terminal remains inaccurate; first-case native on
the exact training mesh gives33.6062%/46.2413%. Initial pit fitting and small
actual mouth errors coexist with large early interface PDE residuals and wrong
pit filling. Keep the requested dimensional-first physical definition and all
negative results; do not promote these weights or attribute failure only to
local/native discretization. Old low-error particle results have different
material groups and cannot be treated as a matched coefficient-only control.

The requested audit of the successful electro operator confirms both use
joint AC/CH,unit fixed PDE loss scales,originalL1residuals,Adam and no causal.
Particle differs in cLe-normalized data losses/grouping,faster LR decay,
gradient-weight EMA,point geometry encoder,batch/time and operator quadrature.
Saved/frozen electro loss ASTs and scalar coefficient/LR/draw calculations are
checked. Reject claiming a missed stagger/causal switch as the proven cause.
Record slower-LR and data-metric controls, then causal/stagger as untested
possibilities; do not launch extra training from a diagnostic question.
Relation: particle-corrosion-physical-pilot.

## 2026-11-06 — Optimize the retained physical corrosion regime

The explicit goal authorizes new physics-only optimization at the unchanged SI
coefficients. Begin short slower-LR and IC/BC-metric controls using development
references for reporting only; preserve final reserved assessments and failures.
Do not restore historical dimensionless physics, relabel native as local, or
claim 2% from low averaged loss. Initial lifting/early-time controls may follow
if joint soft-IC training keeps filling the pit. Relation: physical-optimization.

## 2026-11-06 — Explicit data metric and label-free bounded initial lifting

Optional loss.concentration_scale multiplies concentration IC/BC errors before
squaring; absence retains historical 1/cLe. Optional bounded_exponential lifting
uses gate g=1-exp(-t/tau): phi=(1-g)phi0+g*sigmoid(2z), s=h(phi0)+g*z_s,
c=cLe*s+(cSe-cLe)h(phi). Thus t=0 is exact with no evolved reference, phi stays
bounded, and KKS is retained. The liquid PDE differences use the effective s
and the time JVP includes g derivatives. This constrains only the initial state,
not an interface trajectory. Exponential rather than rational lifting avoids
a persistent O(tau/T) restriction on accessible phase values at late time.
Declare tau and reject this experimental option on the unqualified local-AD
path. Existing checkpoints without the option keep the historical map.
Relation: physical-optimization.

## 2026-11-06 — Resolve early time and measure actual native bias

The new opt-in global log-time rule uses one t=0 PDE node and Nt-1 randomly
stratified positive nodes, tau=.01 declared explicitly. The decoder may use
normalized log1p(t/tau); time JVP remains in physical dimensionless time with
its full chain rule. This intentionally changes the temporal residual measure;
it is not uniform-time unbiased sampling, time windows, or reference labels.
Default uniform draws preserve exact NumPy stream arithmetic. A separate
production-mesh local BDF solve shows6.5794%native/local phase discrepancy,
8.3338%terminal, while interior trace moments average3.93458(expected4).
Do not promise a2%local result solely by training longer; screen half-horizon
on an existing finer reference mesh before any operator/default change.
Relation: physical-optimization.

## 2026-11-06 — Remove redundant IC training for the hard-map branch

The hard initial map requires no IC loss or neural IC query. Subsequent hard
controls use four explicit loss biases/names (AC,CH,two mouth data terms) and
prepare only graph/mouth queries; old soft controls retain five terms. The
first hard5000 run imported the prior five-term source and is preserved as such.
Optional mean_square PDE reduction permits a conventional L2-residual control
of large localized errors; absent option retains L1. These change optimization,
not physical coefficients. Relation: physical-optimization.

## 2026-11-06 — Qualify the initial-lifting derivative range before continuing

For phi=(1-g)phi0+g*sigma with g'(0)=1/tau, the PDE initial tangent F0
requires sigma(t=0)=phi0+tau*F0 in[0,1]. Independent native RHS checks expose
that tau.01 prevents131072initial core-row samples from matching F0 in14330
rows. Tau.001 and.0003 have0violations across64geometries/eight pools. Use the
explicit tau.001 for subsequent hard controls; log-coordinate/sampling scales
remain.01 and have different roles. Stop the just-started old-tau log control
before an update, preserve its source/log/status, then relaunch under a fresh
path. This restriction belongs to the newly tested map; it does not explain
historical soft-IC failures. Relation: physical-optimization.

## 2026-11-06 — Test an initial latent increment and exact prescribed mouth data

The bounded convex blend requires the unlifted neural phase to reconstruct
phi0 rapidly, and random initial outputs replace pure phases by approximately
one half at positive time. Test an explicit latent_additive alternative:
z=z0+log1p(t/tau)*z_theta, s=h(phi0)+log1p(t/tau)*s_theta, with z0 the known
initial tanh coordinate only. It gives an unrestricted initial phase derivative
where0<phi0<1 and introduces no evolved interface trajectory. Zero-initialize
only the final increment head so the cold field is the known IC at all times;
the PDE, not reference data, must learn all evolution. Explicit exact_mouth
Dirichlet projection fixes only the prescribed mouth nodes/trace and removes
both redundant soft mouth losses. Regional neighbors therefore use the same
exact reservoir values as the independent BDF solver. Retain all old maps and
soft-BC controls. This is a new experimental candidate, not a proven remedy.
Relation: physical-optimization.

## 2026-11-06 — Return to original outputs and isolate early AC/CH strategies

The user explicitly rejects further ansatz complexity and requests diagnosis
against the successful slower-kinetics case, followed by established stagger,
causal and pre-scale ideas. Keep the original phase/KKS output, soft IC/BC,
32uniform random times and current SI physics. Prior custom-map experiments
remain negative records, not the route for new trials. All former jobs are
terminal at this check. First quantify reaction/diffusion time-scale changes
and early physical AC/CH rates; then use exact cold state and source sampling
prefixes for bounded strategy controls. A constant PDE scale is largely
canceled by inverse-gradient balancing, so distinguish it from a post-balancing
CH priority multiplier. Reuse repository stagger masks and adaptive causal
controller; do not treat electro's unused switches as evidence they cannot help.
The automatic broad goal was paused; this turn performs the newly requested
focused diagnosis/finite controls, without automatically changing goal status.
Relation: physical-optimization.

## 2026-11-06 — Prioritize early AC enforcement based on signed dynamics audit

The old20k original-output physical model has mean interface phi_t+83.86 at0,
but its own AC RHS-44.78 and direct native RHS-13.00. Thus incorrect q alone
does not explain shrinkage: the model violates even its own AC evolution sign.
Interface q RMS/cLe is45.05%despitephiRMS.01467 andcRMS.001212. Direct old/new
native early trajectories both grow monotonically over0..05. Double-well bulk
relaxation1/(2kappaN2) changes.0625->.002841; interface diffusion time changes
6.705e-5->.003324, changing their ratio by1090.59. These are diagnostic time
scales, not an exact full coupled spectrum. Under32uniform times91.30%updates
miss t<.002841. Test causal and stagger plus an AC(not CH) post-balancing
priority10, superseding the provisional CH-priority direction. A raw pre-scale
can be canceled by inverse-gradient weighting, so label this priority honestly.
Relation: physical-optimization.

## 2026-11-06 — Resume original-output optimization with resolved initial collocation

The user reactivates the unchanged2%goal. Keep the original output,soft data
constraints and current SI physics. Add an explicit initial_layer time rule:
one0node,seven randomly stratified nodes in[0,4/(2*kappa*N2)],24unchanged
full-domain uniform draws,always32nodes. This deliberately changes the residual
measure,not the PDE or its normalized horizon; no time windows or decoder map.
Strategy controls retain identical cold states,geometry/pool draws and the24
untouched source times; transformed times are declared in runtime metadata.

Also test the equivalent IC metric(phi,s),s=(c-dc*h(phi))/cLe. The prescribed
physical IC uniquely determines s0; no additional data or solution prior is
introduced. The old scaled physical IC metric has a large off-diagonal
Jacobian dc*h'/cLe (about40.6nearphi.5), allowing small phi/c errors to hide a
large qerror. The new metric changes weighting/conditioning only; its zero set
is identical. Compare causal+early sampling with/without this IC metric before
any combination promotion. Existing speculative maps remain unpromoted.
Relation: physical-optimization.

## 2026-11-06 — Retain a conventional data-only warmup control after saturation

ACpriority10converges to purephi1(ACresidual0,mouthphase loss1) rather than
valid dynamics. A separate original-output control may pretrain only prescribed
IC/BC for1000updates,then enable the same causal PDE objectives. No positive-time
field target is introduced. Reuse dynamic objective masks; keep adaptive causal
epsilon frozen during data-only warmup and retain optimizer state at transition.
Its5000budget is1000data+4000PDEupdates,which must be reported explicitly.
This is a later controlled option,not assumed to improve the pending early/IC
controls. Physical coefficients and the single global-time network are retained.
Relation: physical-optimization.

## 2026-11-06 — Screen a conventional warmup/MSE causal recipe on original outputs

The first early+naturalIC5000control improves phase35.69->30.57%but still has
wrong dynamics. Next screen10000updates:1000data-only warmup,then9000PDE,
conventional mean-square physical residuals and min_mean_causal_weight.1.
The previous.5requires roughly half the32times active even before the initial
layer is learned; .1permits stronger early focus while remaining above1/32,
so epsilon still relaxes if only one time is active. This is a combined standard
recipe,not a one-factor attribution or a changed output ansatz. Report its5k
checkpoint separately from10k and the unequal PDE budget. Physical parameters,
original mapping,sampling prior,optimizer and single global network remain fixed.
Relation: physical-optimization.

## 2026-11-06 — Validate equivalent global time-integral residuals before training

The conventional warmup/MSE/causal10000trial ends30.2678%phase,not a solution.
Test the equivalent IVP form y(t)-y0+integral_0^t G(y)=0 using the original
network/physical coefficients. Every endpoint remains tied to the prescribed
initial field; no predecessor is frozen and no output ansatz is introduced.
Use composite Simpson quadrature at32resampled endpoints plus31midpoints,
including0,T and the resolved initial layer. Substitute the known initial field
only in G(0),consistent with the IVP. Standard softIC/BC remain.

Independent BDF dense-output checks on the production geometry across32random
rules give Simpson consistency defects:phase mean.0544%,max.1105%;concentration
mean.1267%,max.2193%. Trapezoid is materially worse. These are quadrature defects,
not a bound on optimized trajectory error. Validate polynomial exactness and
physical RHS/signs,then profile actual memory/training. The original strong
PDE/JVP will still be audited on predictions. Relation: physical-optimization.

## 2026-11-06 — Reject oscillatory integral fields and test existing SOAP

The integral 5k candidate lowers development phase error to 25.20% overall /
18.13% terminal, but shrinks/regrows nonphysically. Whole-graph original PDE
audit confirms nonconvergence (first-geometry native error 22.52%); do not
extend it solely for the terminal metric. Next use the established SOAP factory
with the original strong residuals, original outputs and the completed
causal/initial-layer control's exact model and sampling. This is an optimizer
comparison, not another output ansatz or changed physical parameters.

Extend strategy-control validation only for explicit Adam/SOAP selection;
all other optimizer settings remain equal. Require byte/array-identical cold
model and input traces; initialize each optimizer with its own factory state.
Do not deserialize Adam state into SOAP or claim identical optimizer states.
Report the exception explicitly in runtime metadata. No default promotion.
Relation: physical-optimization.

## 2026-11-06 — Test actual causal focus rather than only its enable flag

The paired SOAP 5k ends30.18%phase,not better than Adam early-causal29.46%.
The warmup/MSE causal run's final last-time weight is.746(mean.845); reducing
only min_mean_weight did not make its eventual temporal focus strong. Its
existing controller increases epsilon only when last weight exceeds.9, so
weak late suppression is consistent with the configured policy.

Next paired10k keeps the same original fields,MSE,1000datawarmup,naturalIC,
time/geometry draws and Adam,changing controller thresholds to
max_last_weight=.1,min_mean_weight=.05. Epsilon remains adaptive,initial1,
cap100,step1.1. These are explicit optimization thresholds,not physical
constants or guaranteed improvements. Inspect actual weight histories and
early dynamics before extending or combining further changes. No extra output
mapping,reference targets or fixed previous-window solution is introduced.
Relation: physical-optimization.

## 2026-11-06 — Separate known IC fields before adding another output prior

Strict adaptive causal10k ends27.95%phase,still wrong. Its5k early audit improves
the initial interface derivative to-9.77(reference-13.00),but its ownACRHS is
-5.29,and later driving remains wrong. Natural-variable IC errors are still
material. On one known initial-bank geometry the phi/s IC MSE values are
7.27e-5/8.89e-5,but their parameterL1gradient norms are.886/4.016. The merged
IC loss therefore does not independently balance both fields; this is a
diagnostic small sample,not a proven sole cause of nonconvergence.

Test only splitting that equivalent IC metric into two independently balanced
losses. Keep original outputs,physical AC/CH,MSE,strictcausal,1000warmup and
the same10kmodel/Adam/input schedule. Six declared losses replace five; no
new target,initial ansatz,Sobolev penalty or evolved reference is introduced.
This conventional grouping test precedes another structural modification.
Relation: physical-optimization.

## 2026-11-06 — Native evolution from the learned IC vetoes more IC constraints

Independently integrate the unchanged full production-native PDE from the
strictcausal final prediction at0. Its trajectory differs from the prescribed-IC
native trajectory by only.071996%phase overall/.028920%terminal. Phase-only
IC perturbation gives.073872%/.031094%;liquid-only.003161%/.002342%.
Thus this model's remaining~28%neural error is not explained by amplification
of its remaining IC error. Remove the not-yet-run six-loss IC split and its
preset/tests,retaining the diagnostic and decision record. No training run used
that proposed grouping. More IC constraints are not the next remedy.

Next change only the already-implemented logarithmic decoder time coordinate,
using tau=1/(2*kappa*N2)=.00284091. The first reaction time then spans about
.118of the embedding coordinate rather than.00284,while physical times,
sampling,PDE coefficients and full physical-time JVP remain unchanged.
Use original outputs/softIC/BC,strict adaptivecausal and the exact10kcontrol
input schedule. This is an input-coordinate resolution test,not another output
ansatz or time-window solution. Cold model/Adam bytes remain identical;
strategy-control validation explicitly permits only this existing coordinate
option in addition to prior declared choices. Relation: physical-optimization.

## 2026-11-06 — Test bounded KKS row elimination of the time-derivative coupling

The original output map gives c_t=cle*s_t+dc*hprime(phi)*phi_t. Atphi.5
the two raw-rate rows,normalized separately,have cosine.998786 and condition
40.58;this is a local rate-channel Jacobian,not a network Hessian. Native
initial interface rates arephi_t-13.00,s_t806.95,c_t10.16;the original PINO
instead givesphi_t+83.86,s_t-151.35,c_t114.39. Strictcausal learns the initial
rates much better but later dynamics still fail. Diagonal pre-scales alone
cannot remove this derivative cross-term.

Test the bounded equivalent row operation Rtilde_c=R_c-dc*hprime(phi)*R_phi,
retaining R_phi. For original outputs it is evaluated stably as
cle*s_t+G_c-dc*hprime(phi)*G_phi,where y_t+G=0. The mixing coefficient is
bounded by1.5*dc;there is no inverse tanh Jacobian,new physical parameter or
singular pure-phase division. Both residual zeros are exactly the original
AC/CH zeros;CH physical residual remains an independent acceptance diagnostic.
Differentiate the complete transformed loss,including its state-dependent
coefficient. Retain original output/softdata,strictcausal,MSE and10kbudget;
compare against the completed strictcausal control. Validate the algebra,
rate decoupling and parameter gradients independently before training. Run only
after the pending log-coordinate control finishes. Relation: physical-optimization.

## 2026-11-06 — Isolate single-geometry optimization before more residual variants

Bounded KKS row elimination10k finishes28.7734%phase overall/40.2496%terminal,
without improvement. Keep its audit/provenance but do not promote it. Next use
the original strong physical residuals and the existing strictcausal recipe on
one fixed previously generated training geometry. Retain SI coefficients and
the same192-wide network;remove rolling geometry,not physical complexity.

Use B1,Ncore1024,Nt32,IC4096,32fixedcomplete-halo pools:per-update PDE/IC
point counts match B4,Ncore256,IC1024. This changes geometry/batch/sampling
structure together and uses a fresh recorded runtime seed,not a one-factor
paired claim. Periodic evaluation remains on the distinct development4;the
actual diagnostic metric is separately computed on the reused training
geometry against its existing direct-native solution. No evolved fields enter
updates. A single-geometry success would not establish operator generalization
or achieve the held-out local-FEM goal. No new PDE method or output prior.
Relation: physical-optimization.

## 2026-11-06 — Keep ordinary optimizer/CH-priority controls on the fixed case

Single-geometry10k remains24.3833%phase against its direct-native solution
(26.8538%against same-mesh local). Thus the main difficulty already exists
without geometry variation;increasing the geometry library is not the next
remedy. Early whole-graph AC/CH RMS is.127/.151,but later CH remains~.3 and
the pit stops growing. These differently scaled residuals alone are not proof
of parameter-gradient dominance.

Test two standard options using this completed fixed case as the exact cold
model/input control:SOAP with the improved naturalIC/warmup/strictcausal recipe,
and Adam with post-gradient-balancing CHpriority10. The earlier SOAP trial used
the less successful physicalIC/no-warmup recipe,so it did not cover this
combination. Do not call post-balancing priority a raw pre-scale or a physical
coefficient. Keep every other setting equal. Source sampling is fresh
initial_layer;extend replay validation only to identical declared source/target
initial-layer rules,and never transform saved times twice.

Run these two fixed-case controls concurrently:the measured source peak is
5.239GiB active/8.998GiB pool on32GB,and preallocation stays off. This is an
accuracy comparison,not a fair wall-time benchmark under concurrent load.
SOAP has its own factory-cold state;both share the exact cold model and draws.
These are single-geometry diagnostics,not held-out operator or goal qualification.
Relation: physical-optimization.

## 2026-11-06 — Check gradient metric and refresh lag before changing the physics

The post-final fixed-case gradient audit has AC/CH cosine+.259,not strong
mutual cancellation. With held logged weights,the IC L2gradient contribution
is~20.1 versusAC.61/CH.79. The full combinednorm20.8is83%of the sum of
individual norms. This is one post-update sampled batch,not proof of a global
cause. The inverseL1balance and25-steprefresh do not imply balancedEuclidean
updates;low ICvalue alone does not imply small weighted ICgradient.

Prepare an optional inverseL2-gradient norm with stable scaled accumulation,
and a single-case every-update-refresh control. Preserve the exact historical
L1path by default. Check both ordinary/causal fullAdam updates independently.
Keep PDE/outputs/IC/BC/sampling/optimizer unchanged;report the two normalization
changes as a combined control,not separately attributed effects. Decide whether
to run after the pending SOAP/CHpriority results. No new physical parameter,
residual ansatz or reference training target. Relation: physical-optimization.


## 2026-11-06 — Test whether persistent causal discount stalls the late trajectory

The L2/every-update single-case control completes at24.6386%native phase versus
24.3833%baseline. Its late causal weight is still.032at10k,mean.354. Better
gradient balancing did not recover dynamics;do not promote it or claim the
one-snapshot IC-gradient imbalance was the cause. BC errors remain small.

Run two exact cold-model/Adam/input controls on this completed L2 source:joint
PDE throughout(after the unchanged1000datawarmup),and adaptivecausal through
update5000 followed by joint full-time PDE. The latter tests initial fitting
followed by release of late-time suppression,not a frozen time-window solution.
Keep one global model,the physical parameters,all data and the10kbudget fixed.
An explicit loss.causal_steps controls the release;effectiveepsilon becomes0
and all temporalweights1,while the positive controller state is frozen. Test
the complete released physical loss/Adam update against ordinary training.
The two runs may overlap with preallocationoff using measured single-case
memory;do not compare overlapping timings as an isolated speed benchmark.
Do not introduce new output maps or evolved-reference labels. This is a
single-geometry optimization diagnostic,not held-out local-FEM qualification.
Relation: physical-optimization.


## 2026-11-06 — Prepare a global-network time-horizon curriculum for a stalled front

Dense-time diagnosis locates a good short trajectory(phase.14%at.0091),then
transport/front failure. On the true late front,predictedphi>.99and its map
Jacobian falls to.000249. This supports optimization trapping in an incorrect
nearly stationary phase;it does not prove a full-network Hessian mechanism.
Keep the pending causal-release/joint controls to completion before judging.

If both remain poor,test progressive random-time coverage with one global
network:unchanged1000datawarmup;then increase the sampled global-time horizon
exponentially from.02to1over4000updates;then5000full-domainupdates. Preserve the
eightoriginalearly-time slots(.01136band)and rescale only the24globaldraws.
No physical coefficient,output mapping,BC,IC,model or optimizer is changed.
Physical-timeJVP is evaluated at the actual rescaled times. This is a declared
curriculum measure,not uniform full-time sampling during the ramp.

Every subinterval is queried from the same current model;no predecessor or
intermediate field is frozen and no reference target is introduced. This
precedes another output ansatz or an unboundedinverseJacobian residual. The
three explicit optional sampling settings are validated/replayed. Pair source
must be a completed non-curriculum joint run;verify coldstate and actualtime
transformation independently. Single-case evidence is not operator success.
Relation: physical-optimization.


## 2026-11-06 — Honor explicit goal pause; show saved physical fields only

The user paused optimization while asking to inspect current fields. The
conditional horizon test had already started. Suspend only its verified owned
process group618216(owner618216/child625528)withSIGSTOP,preserving RAMstate and
preventing automatic follow-up stages. Read back the appgoalstatuspaused and
verify bothprocessstatesT;recordPID/startticks in externalhorizon_pause.json.
Do not resume without a userrequest or start a duplicate run. The ownerjournal
still saysrunningbecauseitsprocessissuspended;pauseevidence takesprecedence.

Use the latest completed joint10k fieldarrays and the samegeometrydirectnative
reference for visualization. Checkpoint/points/times/KKSidentityandderivedL2
are checked. No training or newreference solve follows the pause. Preserve
negative25.93%phaseoverall/34.15%terminal result;~2%localgoalremainsunmet.
Relation: physical-optimization.


## 2026-11-06 — Check actual BC precision and prepare sustained stagger

User suggests mouth precision/CH fitting. Verify actual saved jointconfig and
code:mouthloss is mean((c/cLe)^2),cLe=.0356643,allactualDirichletnodes covered.
Do not reject this hypothesis merely because absoluteerrorsare~1e-5. Frozen
exactBCprojection barelychangesCH_RMS at.1(.39827->.39833);this isolatesan
instantaneousoperatorcontribution,not cumulativeboundarysensitivity. Current
CHresidualis~45%ofnativeconcentrationrateRMS,sointeriortransport isunresolved.

Currentlatestrecipeisjoint. Historicalstagger5k onlyalternatedfirst2000updates
andusedadifferentloss/samplingrecipe;do notclaimitexcludesuser'ssuggestion.
Prepareonlya9000PDEupdate25AC/25CHalternatecontrolaftertheunchanged1000data
warmup,retainingcLeBCnormalizationandIC/BConallupdates. Validateonlythesetwo
configdifferencesandactualinputreplayagainstcompletedjoint10k. No physical
change,newoutputprior,trainingorautomaticresume. Goal/horizonremainpaused;
READMEandreceiptlabelthepresetuntrained. Relation:physical-optimization.


## 2026-11-07 — Execute the user-authorized sustained-stagger control

The user explicitly says to try the prepared stagger scheme. Run only that
finite cold10k experiment against completed single_joint10000-01:1000data-only
updates,then25AC/25CHalternating for9000PDEupdates. AllIC/BCterms stayactive,
includingcLe-normalized mouthconcentration. Keepphysicalcoefficients,original
outputs,network,Adam/LR,gradientbalancing and actualconditioning/core/time draws.
The reused singletraininggeometry is an optimizationdiagnostic,not held-out
operatorqualification. Check completecoldmodel/Adam and allactualinputdraws.

The older horizonowner/group618216 remains SIGSTOP-suspended;this request
selects stagger and doesnotauthorize resuming that different experiment.
The broadappgoal ispaused and~2%localaccuracyunmet;this finite experiment is
newlyauthorized. Evaluate originalunweightedAC/CH anddataerrors aswellasphase,
totalconcentration andKKSliquidL2. Noevolvedreference targets,automaticlater
experiments,SOTApromotion,Gitoperation orcleanup. Relation:physical-optimization.


## 2026-11-07 — Retain sustained-stagger as a negative coupled-PDE control

Matched10k finishes:phase25.93%->25.59%overall/34.15%->34.01%terminal;liquid
52.47%->38.62%,butCH_RMSat.1 .398->.455andAC .112->.560. Mouthcmaxalsoincreases
2.75e-5->9.07e-5. Corrodedfractionremains5.36%vsnative17.48%. Thus thisshared
network25/25lossalternationimprovesliquidvaluesbutdoesnotrecovercorrectcoupled
dynamics. Keepdefaultunchanged;donotclaimtheuser'sBCconcernistherebyexcluded,
orallstaggermethodsdisproved. Noautomaticlongertrialorothernewexperiment.

Exactcoldmodel/fullAdam/actualsamplingandnumericalcoresourceparitypass.
Independentfullgraphevaluationanddensephysicaltimeauditpass. Localplotvariable
shadowingfailedonlythecomparisonrenderer;renameandreport-onlyrecoverypass,
withidenticalnumericresultsandpreservedfailurejournal. No retraining.
Thebroaderappgoalremainspaused/unmet,andtheoldhorizonprocessgroupremainssuspended.
Relation:physical-optimization.


## 2026-11-07 — User permits easier physics while retaining visible particle effects

The user explicitly relaxes the fixed-parameter requirement:seek an easier
corrosion case that still covers substantial area and visibly interacts with
ceramic particles. Continue this task with that revised scope;do not reinterpret
the old high-mobility failures as successes. Preserve the old presets/results.

First screen direct native solutions on three known development geometries.
KeepD,A,omega,alpha,cSe,cLe,Lc50um,interfacewidth,pitandparticles fixed. Change
actualmobilityL and physicaldurationTc,then derive every dimensionlessgroup.
Candidates:L2e-9 withTc250/350/450s,andL5e-9/Tc140s;includeL2e-6/Tc5s as the
hardcontrol. These empirical case-design choices are not a material calibration
or a guaranteed convergence remedy. Normalizedtime stays0..1. Count corroded
fraction/netgrowth and wetted particleperimeter,not only visualarea.

Select a moderate candidate from reference morphology before purephysics cold
PINO training. Favor the proven joint original-output recipe over the failed
25/25stagger; no new outputprior or evolved-field targets. Verify new reference/
input metadata match newSIcoefficients. Oldhorizongroup remains suspended.
NoGitoperation,cleanup or automatic claimof~2%on the oldparameterproblem.
Relation:physical-optimization.


## 2026-11-07 — Select moderate long-duration activation regime and train joint PINO

Screened3geometries:moderateL2e-9/Tc350scovers24.35%andinteracts4–5particles,
versushard17.97%;mild18.50%,longer33.56%. Selectmoderateasfirstrecoveryrather
thanmaximizingareaat450s. Keepallotherphysical/geometricparametersfixed.
Derivedgroups119/74.9/12.32/.00721restoreareaction/transportbalancecloseto
historicalsuccess. Thisisadifferentphysicalregime,notsolvingoldL2e-6case.

Newlocalreferencefirstcase space sensitivity.079%phaseandtime negligible;
productionnative/localphasebias~2%on4devgeometries. Newcanonicalinputgeneration
matchesalloldknownarraysexactlywhilemetadatacorrectlychangesL/Tc. Start20k
coldoriginaljointMAE/Adam/width192/Nt32withrollinggeometryandspatialpools.
Do notcarryoverfailedstagger/custompriorsorclaimaccuracybeforecompletion.
Oldpresets/defaultandhorizonpauseunchanged;referencefieldsareevaluationonly.
Relation:physical-optimization.


## 2026-11-07 — User selects fewer particles farther from the initial pit

The user explicitly requests fewerparticlesandlargerinitialseparation. Set6
instead of8,pitclearance.075instead of.03,andpairclearance.055instead of.035.
Retainatleast2particleswithsurfacegapbelow.16,sointeractionoccurslaterwithout
removingit. KeepselectedmoderateSIphysicsL2e-9/Tc350sandallradii/shapeprior.
Thischangesgeometryprior,countandspacing,notPDEtermsorinitialpit.

Initial90%phase contour is.0376outsidephi.5. Oldminimumgap.03canthereforeplace
particlesinsideinitialdiffuseinterface;newgap.075moveswallsintophi>=.9877.
Thisreduces,butdoesnotexactlyeliminate,initialNeumannincompatibility. Quantify
actualwallnormalderivativesbeforeclaimingitisthecause;oldernear-pitcasealso
hadsuccessfulruns,soitcannotbyitselfbeadefinitiveexplanation.

UseanoptionalCLI runtimeseedonlytomatchtheeight-particlemoderaterun'scold
model/Adamandactualcondition/core/timedraws. Seedremainsabsentfromstrategy
configs;defaultfresh-randombehaviorstaysunchanged. Rejectexplicitseedwith
existingcomparisoncontrols. Validateruntimeoptionandthenverifyactualbytes/
arrays. Existinghardhorizonstaypaused;nomid-runphysics/geometrymutation.
Rebuildallknowninputsandlocal/nativereferencesforthenewsix-particleprior.
NoGitoperationorcleanup. Relation:physical-optimization.


## 2026-11-07 — Validate later particle interaction before the six-particle trial

New64layouts havenoinitialphase-band/horizonoverlap,versus11/64and40/64old.
Medianinitialnormalq/cLeRMSdrops.11217->.0009068. This supportsreducingearly
compatibilitylayers,butdoesnotproveithascausedtheoptimizationfailure.
Newdirectreferencesstillcorrode29.5%andaffect3–5particles,mostlyafter.4..7,
solargerinitialgapsdonotremovethephysicaleffecttheuserwantstosee.

Localfirstcase spacecheck.1007%phase,time negligible;native/localbias~1.76%.
Start20kcoldsix-particlejointPINOonlyafterthemoderateeightownerclearedallstages.
Oldeightfinished34.12%localphase,soonlychangingL/Tcwasinsufficientforthatcold
run. Matchitscoldmodel/fullAdamandactualslot/pool/timedrawsviaCLIprovenance,
notaseedstrategyfield;spatialcoordinateschangeintentionally. Initialpairchecks
pass. Keepnewgeometryandinit/drawchangesseparateinreporting;fourdevelopment
casesperpriorarenotapopulationcausalityproof. Nodefaultpromotionyet.
Relation:physical-optimization.


## 2026-11-07 — Complete the fewer/farther particle trial without promotion

The user-selected six-particle prior, pit gap 0.075 and pair gap 0.055, restores
useful cold convergence under moderate SI physics L=2e-9/Tc=350 s and the
original joint AC/CH recipe. The actual 20k endpoint on four development cases
has phase 3.091% overall/5.985% terminal against local FEM, and 1.637%/3.110%
against direct nonlocal. Native terminal IoU is 97.95%; all owner stages,
20k online draws, complete final slots and eight saved-field metrics pass.

Keep the case as an explicit preset. Do not silently promote it as the solution
to the old high-mobility problem or claim a near-2% local result. Fewer particles
and larger separation changed together; matched initialization and logical
sampling support the combined geometry change, not either factor separately
or cross-seed stability. Preserve the negative eight-particle control and
independent local/native references. No automatic additional training, default
promotion, Git operation, cleanup or resume of paused horizon group 618216.
Relation: particle-corrosion-physical-optimization.


## 2026-11-07 — User requests a modest capacity increase on the six-particle case

Compare a cold 20k width256/spatial_features128 model against the completed
width192/spatial_features96 model. The sin/cos embedding grows192->256 and
four attention heads grow48->64 features each. Keep conditioning depth2,
FiLM decoder depth3, frequency scales, six-particle geometry, SI physics,
original joint losses, Adam/LR schedule, batch/core/time counts and online
pool settings unchanged. This is a joint backbone/embedding capacity control,
not a width-only or head-count experiment.

Reuse the exact initial known-input bank and local/native development references.
Replay the baseline runtime seed only to match all actual slot/pool/time draws
and rolling physical input identities; it remains absent from strategy configs.
Different parameter shapes require fresh model/full Adam state, so exact cold
weight equality is neither expected nor claimed. Record parameter counts and
production first25-step peak memory, including gradient-weight refresh. If the
declared model fails, preserve that failure instead of silently reducing batch,
core count or changing numerical settings. Audit all input traces and final
saved fields, then compare actual endpoints. No default promotion, Git action,
cleanup or resume of old horizon group618216. Relation:physical-optimization.


## 2026-11-07 — Retry width256 with an explicit contiguous allocator pool

The first attempt exits with RESOURCE_EXHAUSTED before any optimizer update,
requesting one20.52GiB buffer under the default non-preallocating allocator.
Preserve run01, its journal/trace/source/initial states and traceback. Allocation
fragmentation versus a total-memory shortfall is not yet established.

Attempt02 keeps exactly the same width256 numerical configuration and runtime
seed, but declares XLA_PYTHON_CLIENT_PREALLOCATE=true and memory fraction0.90.
The5090 has32GiB and only the explicitly paused old job's~671MiB context remains.
Do not reduce batch/core/time counts or alter physics/losses silently. This is
an explicit resource-policy retry, not an accuracy improvement or checkpoint
continuation. Audit new cold state/draw equality with failed01, and input stream
parity against width192. No other numerical trial follows automatically.
Relation:physical-optimization.


## 2026-11-07 — Complete width256 control with a modest gain and retain both presets

Same-stream cold20k width256/Fourier256 lowers local phase3.091%/5.985% to
2.933%/5.757% and native1.637%/3.110% to1.450%/2.781%, on the same four development
geometries. All four local phase/concentration overall/terminal case errors
improve. This is a modest gain, not a near2% local result or cross-seed proof.
Final20k input/source identity, full online replay and eight independently
recomputed physical-field files pass. Retain the real15k2.805% monitor minimum
as a saved checkpoint, separately from the fixed-budget endpoint.

Attempt01's pre-update memory failure is preserved; attempt02's explicit90%
preallocation succeeds with identical cold state/config. Completed-run time
23.35→28.47min, held median49.06→62.94ms and active peak15.66→20.69GiB. Report
resource policy and the failed attempt separately; do not silently change the
batch/core/time counts or label reservation as active memory. No extra numerical
experiment, default/SOTA promotion, Git operation or cleanup. All new owners
are terminal. Old horizon group618216 remains paused. Relation:physical-optimization.


## 2026-11-07 — Document the user-accepted six-particle width256 result

The user accepts the physical fields and asks to update this example's README.
Select the actual width25620k model_final endpoint as the representative result,
not the15k monitor minimum. Rewrite stable problem/physics/architecture/sampling/
usage guidance around six farther particles and L2e-9/Tc350s. Publish the first
three of the four development geometries with direct-native interface overlays,
and report independent local FEM and native metrics separately. Preserve old
high-mobility and dimensionless results as explicit historical comparisons.

Update the existing centralized PNG/SVG slots and their direct-path provenance,
not duplicate raw arrays/weights or add research galleries to Git. Extend only
CPU documentation renderers; no PDE/train/network changes, inference, training
or new reference solves. Keep the numerical train_default selector unchanged:
commands explicitly select train_physical_spaced_w256.py for the documented
result. User acceptance of documentation is not an implicit default/seed/Git
promotion. Archive this accepted finite study after verification, while retaining
the unmet near2% local aspiration and the old paused horizon recovery record.
No commit/push or cleanup is authorized. Relation:physical-optimization.


## 2026-11-07 — Finish the accepted particle-corrosion README publication

The README and root overview now describe the six-particle50x30um/350s width256
20k result, with separate local FEM/native errors and explicit reproduction
commands. The centralized PNG shows first3of4 development layouts at five times;
its native contours are labeled explicitly. The matching SVG contains18actual
particle paths across the same three layouts. PNG+SVG total242287bytes, replacing
the old slots. Other10case PNG/SVG files and their case metadata remain byte/
value-identical; all6PNG and6SVG budgets pass.

The CPU renderer independently checks all4local and4native saved-field norms.
All146local documentation links,79frozen numerical/model source files and
AST/JSON/XML checks pass. An initial SVG-count oracle included the legend;
it was corrected to count path elements, with no geometry/image change.
No inference, training, new reference solve, numerical-default change, Git
operation or cleanup. User acceptance completes this finite study/documentation
scope; archive its MD/JSON while retaining the unmet2% aspiration and explicitly
paused old horizon recovery. Relation:physical-optimization.


## 2026-11-07 — Publish the six-particle case in the main example tables

The user authorized the homepage update, commit and push. Place the six-particle
350 s result alongside the principal PINO examples in both tables. Link the
explicit width-256 preset's run guide because its inputs and launch settings
belong to this documented case. Preserve the four-geometry scope of the two
reference comparisons.

Include the related pending physical studies, presets, numerical code, regressions,
curated images and SI unit documentation. A README-only commit would omit
dependencies of the documented recipe and figure renderer. Follow the local dev
commit and regular merge into main, then push only main. Relation: the archived
physical optimization study and its six-particle documentation publication.

## 2026-11-07 — Prototype three research-site reading orders before deployment

The user requests a GitHub Pages research site and explicitly stages the layout
review first. Put three local, dependency-free previews under `website/`, since
`site/` is reserved by the repository's generated-output ignore rule. Reuse the
five curated figures and share one set of case summaries and comparison scopes
so the alternatives can be judged on reading order. Defer a site framework,
workflow and Pages configuration until a layout is selected. The current private
repository requires a separate check of Pages eligibility and publication scope.

Use distinct descriptions for the symmetric regional diffusion operator and
moment-corrected channel stencils. Describe finite-horizon no-exchange closure
and retain time JVP and the channel's streamfunction curl in the AD accounting.
Show optional loss tools separately from selected recipes and attach every
reported number to its actual reference and cohort. A single shared error
leaderboard or generic zero-flux claim would obscure those distinctions.
Relation: six-particle homepage publication and the five primary PINO cases.

## 2026-11-07 — Build the selected technical report as static HTML with KaTeX

The user selects the technical-reference design and asks for standard LaTeX
equations. Use authored Markdown and a small lockfile-pinned static build under
`website/`. Pre-render KaTeX HTML and MathML and bundle the stylesheet and fonts
so the report is readable locally and under a repository subpath. Replace the
layout chooser with the chosen report, preserve the five curated figure pairs
as the only scientific images bundled, and link to repository source rather
than copying the research tree into the output.

Organize the report as an overview, three method chapters and five detailed
cases, with a consistent reference scope and reproducible commands per case.
A client-side router, CDN math renderer and hosted prototype add requirements
that are unnecessary for a static technical report. The user defers the GitHub
Pages decision. Relation: research-site layout prototypes.

## 2026-11-07 — Publish the technical report through GitHub Pages

The user authorizes committing, pushing and deploying the selected report.
GitHub accepted Pages in Actions mode for the private project repository and
assigned the public project URL. Publish the built `website/dist/` artifact
only. Build on relevant main-branch changes and on manual dispatch, and scope
the Pages and OIDC write permissions to the deploy job. The source repository
continues to use the local dev to regular main merge workflow.

Keep site source and automation in separate commits so a workflow credential
problem cannot prevent publishing the source commit to the repository. A
branch-based Pages source would need generated files in Git. Relation: the
technical report implementation and its local validation.

## 2026-11-07 — Separate point encoding and weighted spatial reads in the report

The user asks whether weighted cross-attention runs inside the point encoder.
The selected heterogeneous point operator independently lifts each point in
`encode` and reads the resulting contexts in `prepare_encoded`. The query
state changes across spatial blocks while the boundary and domain contexts
stay fixed. Normalize with the point measures in each stream and average the
two messages. Place the quadrature label on the spatial query read rather
than the point encoder. Relation: technical report architecture diagram.

## 2026-11-07 — Draw both context reads in the geometry decoder

The user requests the full boundary/domain data flow and authorizes commit
and push. Give each point stream an independent encoder and K/V path. Fan the
same coordinate query into both weighted reads, show the per-stream quadrature
normalization and average the messages before updating the query state. Keep
the fixed-domain patch path separate so the shared decoder pattern does not
look like a merge across cases. The prior single attention label obscured the
two reads. Relation: point-operator architecture clarification.

## 2026-11-07 — Show layerwise FiLM in the temporal decoder

The user asks whether the bottom FiLM label represents one final-layer
operation. The selected decoders prepare spatial features first, then use a
time MLP to produce separate scale and shift vectors for each of three hidden
layers. Each hidden layer applies linear, FiLM, and GELU in order, before the
linear output head. Expand both diagram panels and align the report equation
with the implemented scale `1 + gamma` and affine layer. Relation: the
two-stream architecture diagram.

## 2026-11-07 — Release the temporal FiLM clarification to Pages

The user authorizes commit, push, and Pages publication of the reviewed
diagram and explanation. Include the existing validation records with the
three website source files. Use the standard dev-to-main merge and the
existing Pages workflow, then compare the served SVG and both affected pages
with the built files. Relation: layerwise FiLM in the temporal decoder.

## 2026-11-10 — Pair three time injection methods on Electropolish 2D

Use the published nonlinear electro operator recipe and the independent
64-interface local reference bank to assess field error. Compare the existing
three decoder FiLM pairs, relocating the first pair to the query before
cross-attention, and concatenating time Fourier features into the query without
FiLM. Relocation keeps the modulation budget and changes where time can affect
the attention read. A direct query keeps the encoder, width, hidden layers and
output head while changing the time projection. Report the parameter counts,
fixed-update error, common initialization and training samples separately.
Use one full-budget case before extending to a geometry case. Relation: the
attention and temporal FiLM ordering audit.

## 2026-11-10 — Keep spatial attention followed by layerwise time FiLM

The user confirms retaining spatial-only queries for cross-attention and
applying time FiLM in each subsequent MLP hidden layer for the selected
operators. Document the rationale in the Electropolish README. A fixed
spatial query set shares the attention result across times. Moving time into
the query expands the attention reads from Nx to Nt times Nx. The matched
Electropolish runs support the selected design on both local reference error
and synchronized update time. The measured ranking covers one case and seed,
and the direct-query arm has lower parameter count. Relation: the Electropolish
time-injection ablation.

## 2026-11-10 — Isolate Electropolish time sampling before widening the model

The user requests 16 points and a pooled phase error near 2%. The preceding
four-point comparison referred to shared time queries. Change `sample.Nt`
from 4 to 16 and keep the 256 spatial cores, halo construction, condition
draws, optimizer, width 64 and 5,000 updates. Use the audited seed-42 decoder
arm as the baseline and the same 64 local FD101 references for evaluation.
If the pooled phase error exceeds 2.2%, test width 96 at the same time count.
This sequence separates the sampled-time and capacity changes and retains the
spatial attention followed by layerwise FiLM design. Relation: Electropolish
temporal conditioning ablation.

## 2026-11-10 — Extend the four-time Electropolish control to 10,000 updates

The user asks to inspect convergence and extend training if errors still fall.
At 5,000 updates, the four-time, width-64 arm scores 3.985% pooled phase L2
on 64 local FD101 references. The 16-time, width-96 arm scores 3.897% with
a more expensive update. The four-time monitor drops from 5.94% to 5.07%
over updates 4,000–5,000. Extend this smaller control first and isolate the
training budget. Keep the step-indexed learning-rate schedule and sample
streams. A cold run reproduces the prefix without restarting the optimizer
at step 5,000, since the saved checkpoint contains only the model. Relation:
Electropolish time sampling and width comparison.

## 2026-11-11 — Save the temporal sampling control at both training budgets

Extend both 16-time configurations to 10,000 steps and add a fresh four-time,
width-64 paired run. Save the 5,000-step checkpoint on the same trajectory
so the budget comparison controls for cold-run numerical variation. Compare
the four- and 16-time width-64 arms at both budgets, with matched initial
weights, spatial batches and interface draws. Use all 64 native and local
FD101 targets, and compare FD101/201/401 on the same four refinement inputs.
Use another paired seed if the sample-count ranking needs confirmation.
Retain the previous physics and step-indexed learning-rate schedule.
Relation: Electropolish time sampling, width and training budget.

## 2026-11-11 — Repeat the 5,000-step sampling comparison at seed 43

The old four-time checkpoints from matched seed-42 streams differ by
0.443 percentage points on the same FD101 cases. The old four-versus-16
result has the same sign on native and refined local references. Use the
next integer seed for a fresh paired width-64 comparison at 5,000 updates
to see whether the original time-count ranking survives a different
initialization and training stream. The seed-42 midpoint/final pairs test
budget directly. A second seed at both budgets would cost more and is
unnecessary for checking the original 5,000-step ranking. Relation:
Electropolish temporal sample count and reference audit.

## 2026-11-11 — Promote the audited 10,000-step Electropolish operator

The user selects width 96, 16 shared times and 10,000 Adam updates as the
recommended operator default. Preserve the single-interface PINN entry
and freeze the earlier 5,000-step operator recipe for matched spatial
and time-injection controls. Reuse the four predeclared refinement cases
for the curated phase image, with the 10,000-step predictions and the same
FD101 contours. Update the README and the report pages that reuse this
image. Publish source, evidence and one replacement image through a normal
dev-to-main merge. Relation: Electropolish temporal sample count and
reference audit.

## 2026-11-11 — Use the renamed GitHub Pages and repository URLs

GitHub reports the public `NanxiiChen/nonlocal-pino` repository and its
`/nonlocal-pino/` Pages site. HTTP checks confirm the new site and the
old path returns 404. Update current README and report source links.
Pages already advertises the new address and uses relative site
navigation, so retain the existing workflow. Record the former address
in the historical release record. Relation: technical report Pages release.

## 2026-11-11 — Publish the Pages link correction through the existing workflow

The user authorizes the release. Merge the corrected source links through
dev into main and use the existing push-triggered workflow. Match the
workflow run to the main merge SHA and verify the published report at
`/nonlocal-pino/`. Relation: GitHub Pages repository rename.

## 2026-11-11 — Separate PINO spatial sampling from changes to the operator

Hold the graph, quadrature, encoder and explicit boundary losses fixed in the
primary core-count study. For the channel, retain all stencil support needed
for sampled PDE targets and the existing boundary residuals. Compare an
area-proportional draw to a physical boundary-band stratified draw at the
same core count, using area fractions to preserve the original loss measure.
Do not infer neural accuracy or runtime from stencil coverage alone.
For confined CH, treat exact residual-row sampling and a sparse reformulation
as different experiments because the mass projection and dense resolvent
depend on all physical nodes. Reuse historical regular-domain pool comparisons
and propose matched current-preset repeats before any default promotion.
Relation: spatial pool comparisons and the five PINO recipes.

## 2026-11-11 — Screen compact core sets and retime on the current GPU

The RTX 4090 currently reports 49,140 MiB. Keep old device timings as historical
evidence and compare new training arms serially on the same device. Reuse
the opt-in strict-padding controls for the regular domains. Retest the current
Electropolish recipe at two runtime seeds and the Melting recipe at a second
seed. Keep the same first 32 sets and actual condition/time draws within each
pair. Core-set background production can share lifecycle conventions across
examples while per-example defaults follow the measured trade-off.

On 32 saved channel geometries, a 512-core scattered draw requires about 94%
of the domain nodes with complete support. Spatial tiles at the same nominal
budget reduce the union to about 31%. Include tiles in the channel screening
rather than extending four long scattered runs before measuring throughput.
One geometry-specific wall band of width delta with exact area-fraction
weights is sufficient for the first boundary-density test. The explicit
boundary terms and conditioning tokens remain full. Relation: PINO spatial
sampling study.

## 2026-11-11 — Run matched channel and particle sampling experiments

Compare 512 scattered and 512 tile-distributed channel residual rows with
the full-grid control on the current RTX 4090. Preserve 36 time samples, the
full geometry encoder, all physical boundary rows and complete nonzero
stencils. Draw eight tiles with replacement by quadrature mass. Use 64 rows
per tile, with a uniform without-replacement subsample only for larger edge
tiles and an inclusion-probability correction. Use padded fixed-shape buffers.
For ceramic corrosion, put 128 of 256 draws within one interaction radius of
the actual polygonal hole edges and weight by stratum volumes. Use the
published 350 s physics and a separately prepared wall-core bank from the
same input preparation seed, proving geometry and non-PDE payload parity.
Queue GPU arms serially after the already active regular-domain study.

## 2026-11-11 — Keep spatial sampling choices qualified by the completed case

All same-device queues exited successfully. Both current Electropolish pairs
favor rolling, while the new Melting seed43 repeats the prior preference for
fixed on whole-field phase error. Channel 512-core tiles halve scattered-step
time but give21.01%reserved phase at2k versus8.66%scatter and6.99%full.
Ceramic half-wall sampling fails at20k with32.18%local phase versus3.46%area,
also failing against the native reference. Preserve these negative controls.
Do not promote a universal sampling default from coverage or throughput alone.
The common2kchannel budget leaves all development curves declining, so any
longer-budget claim requires its own matched run. Relation: PINO sampling study.

## 2026-11-11 — Promote rolling spatial inputs only for Electropolish

The user requests the improved rolling cases' documentation and best defaults.
Promote the current Electropolish width96/Nt16/Adam10k recipe to the validated
rolling_pool selector, with256cores,32initial sets,3328node/3072edge capacities,
one CPU worker and32prefetch entries. Two paired seeds favor rolling against the
same64localFD101cases, with approximately4–5%additional warm step time on the
current RTX4090. Select the better observed final checkpoint for the curated
four-input figure and report both seed pairs. Preserve the original5k control
presets and saved configurations. Melting's measured fixed-pool preference and
the channel/ceramic negative controls give no basis for a shared default switch.
Update the example/root README, report source and selected artifact pointers.
Relation: completed PINO spatial sampling study.

## 2026-11-11 — Audit Melting pool accuracy before attributing its cause

The user questions the fixed-pool ranking and suspects FP64 or a small test
cohort. Use actual saved model/config/RNG/evaluation artifacts of both paired
runs to check precision and per-input rankings. Distinguish conditional
uncertainty across the eight reused test ellipsoids from initialization
uncertainty across only two seed pairs and devices. A bootstrap over these
inputs cannot establish stability across training seeds. The known chunk-size
forward issue remains a qualification. Relation: PINO spatial sampling study.

## 2026-11-11 — Qualify Melting's fixed-pool ranking by its training endpoint

The checkpoint audit excludes FP64training as a confounder: all four models
are FP32and share paired cold states/actual IC/time streams. Eight reused test
ellipsoids favor fixed at the final5000updates in both seeds. However,seed43
rolling monitor error jumps0.1115%at4750to0.4739%at5000,and its late median
is lower than fixed. The fixed-pool final-model preference therefore does not
identify a better converged generalization floor. Preserve that narrower claim
and the small cohort and shared spatial-draw qualifications. Relation: Melting
pool generalization audit.

## 2026-11-11 — Run the Melting 10k comparison from fresh initialization

The user overrides the continuation proposal with a direct cold-start request.
Run both fixed and rolling arms to10000updates with runtime seed43. Build a
fresh model and Adam state in each arm and retain the step-indexed LR schedule.
Save model-only snapshots at the250update monitoring cadence for endpoint
analysis. No continuation code or old checkpoint loading enters training.
Compare5000and10000states from the same new trajectory. Relation: Melting
pool precision and endpoint audit.

## 2026-11-11 — Retain endpoint-qualified Melting pool results after cold10k

Both authorized cold runs and checkpoint evaluations finish. Final pooled
phase favors rolling0.1002%overfixed0.1203%,while finalterminalphase favors
fixed0.1132%overrolling0.1711%. Five late test checkpoints still fluctuate and
their pooledmedian favors fixed. Preserve the finite-budget/8input scope and
avoid a universal sampling-order claim. New5kmidpoints differ from independent
old5kstates despite exact cold/input prefix identities; ordinaryGPUoptimizer
repeatability remains unqualified. No default promotion follows this run.
Relation: Melting cold10kpool comparison.

## 2026-11-11 — Promote the user-selected Melting rolling10k recipe

The user chooses rolling as the default after the cold10k comparison.
Set the canonical operator to Adam10000 and rolling K256/32initial sets,
1792node/1536edge buffers,oneworker/32prefetch. Freeze the old canonical5k
base before redirecting the fixed-control import, so the rolling/fixed/10k
research presets preserve their exact values and avoid recursion. Record
selected final pooled/terminalphase0.1002/0.1711% on8native test inputs,
late fluctuation and ordinaryGPUrepeatability limits. Runtime seed remains
provenance. Relation: Melting cold10k comparison and user default selection.

## 2026-11-11 — Preserve historical Melting figure provenance in the rolling release

Keep the existing 3D phase isosurface gallery and explicitly identify its
fixed-pool 5,000-step checkpoint. The new selected rolling 10k result has its
own numerical table and artifact pointer. Do not present the historical image
or its separate local-FEM audit as observations of the new model. Re-rendering
and dependency installation are unnecessary for this default/documentation
request. Six focused Melting regressions, saved-config/checkpoint parity and
the nine-page report build pass. The user authorizes publication of the current
code and records via dev commit, regular main merge and main-only push.
Relation: Melting rolling-default promotion and completed sampling study.

## 2026-11-11 — Compare thinner interfaces on matched 3D sphere melting PINNs

Use the existing sphere IC-latent MLP and SOAP for four epsilon values
0.0225/0.015/0.010/0.0075, keeping dimensional M, lambda, R0 and the 5 s horizon
fixed. Reuse the canonical transformed residual for both local AD and the
original six-axis cubic graph. Normalize both PDE objectives by N3 to avoid an
arbitrary residual-amplitude change across widths. Draw identical fresh spatial
core IDs and stratified times, and use explicit zero-Neumann boundary data in
both arms (graph secant versus AD physical derivative). No future fields enter
training. Compare against an independent FP64 local finite-difference RK4
solution on the cube, reduced only by octant reflection symmetry, with
384/512 full-cube equivalent spatial refinement. Avoid the approximate linear
sphere-radius profile as truth. Report positive-time whole-field, reference
interface-band and zero-crossing errors, plus the direct native/local floor.
The old 128-cube graph second moment is 0.6858547757, so its approximation to
the local PDE must remain distinct from optimization error. Do not silently
renormalize that operator or change production defaults. Start with one paired
seed and expand repeats after measuring the cost. Relation: thickness study.

## 2026-11-11 — Require a time-qualified thin-interface reference before training

The first phase-coordinate reference queue fails the epsilon0.0075 time-halving
gate (0.5591% pooled difference); no training starts. Preserve this failed
queue. Strong driving and floating-point saturation of tanh IC tails make
direct phi integration suspect. Switch the isolated reference to the equivalent
local latent PDE u_t=N1*(Delta u-2*tanh(u)*|grad u|^2)+N2*tanh(u)-N3,
and retain the exact stable graph difference/Jacobian ratio for native solves.
This changes reference coordinates, not the intended physical PDE, IC or BC.
Check the graph identity independently and verify second-order local chain-rule
consistency plus spatial/time refinement. Keep an explicit phase-coordinate
option for diagnostics; do not reinterpret the failed reference as qualified.
Relation: thin-interface derivative study.

## 2026-11-11 — Keep thin-interface training failures and audit metric resolution

The equivalent latent references pass the time gate; a read-only independent
review confirms the equations and thick-reference coordinate agreement.
Preserve learned fields and actual sampling before zero-crossing diagnostics,
and report missing/multiple crossings explicitly instead of losing a failed
optimization result. Compute learned-versus-native metrics in addition to the
common-local scores. Label direct native/local differences as a baseline,
because the neural objective also includes a boundary secant penalty. Recheck
the thinnest final fields on128^3 evaluation queries after the serial GPU queue;
the standard64^3diagnostic grid may underresolve interface-weighted metrics.
These are postprocessing improvements, not mid-run training changes.
Relation: thin-interface study and independent numerical review.

## 2026-11-11 — Restart all thin-interface pairs for a cold 10k budget

The user explicitly requests rerunning every just-tested arm from initialization
for 10000 updates. Retain four widths, two paired runtime seeds, both derivative
methods and the qualified local/native references. Keep the original 5000-step
artifacts. Thin runs were still improving at 5k, so stretch the common SOAP
decay period from1000 to2000 updates, preserving initial1e-3, decay factor.5
and minimum1e-5. This is a new longer-budget recipe, not an isolated step-count
ablation against the older schedule. Compare5k/10k checkpoints within each new
trajectory as well. Record both budget and decay period explicitly in the finite
owner journal; the postprocessor must validate the actual saved configuration.
Serialize GPU training after the older queue's final diagnostic, reuse references
without solving them again for training, and leave production defaults unchanged.
Relation: thin-interface derivative study and user cold-restart instruction.

## 2026-11-11 — Record an explicit FP32 checkpoint replay tolerance

The completed5kqueue's dense diagnostic stops on the third thin checkpoint
(seed43/nonlocal), after both seed42dense evaluations. Strict2e-6replay tolerance
finds differences up to2.86475e-6, with shown violations in the hard initial
field. Thin IC sensitivity magnifies coordinate roundoff, but the exact cause
is not proved. Preserve the failed journal. For new diagnostics use explicit
absolute phase tolerance1e-5 and relative0, record initial/positive-time/global
maxima, and still reject nonfinite, shape-mismatched or larger discrepancies.
This diagnostic tolerance does not change training or the saved reference.
Relation: thin-interface cold10k restart.

## 2026-11-11 — Close the paired thin-interface study without a method promotion

All16cold10k arms and dense postprocessing pass; independent saved-array norms,
initial states and input streams agree. The current unrenormalized128^3six-axis
graph is less accurate than localAD at all four widths against commonlocalFD512;
nonlocal error rises0.2235->0.8783%as the interface thins. Its warm update is
about7.5%shorter. Native/local baseline and learned/native errors indicate a
substantial discretization contribution, not an exact irreducible floor.
Do not claim a universal nonlocal disadvantage or precision beyond the refined
reference's resolution. Old5k versus new10k changes both budget and LR decay;
new5kmidpoints already show most recovery. Preserve all negative/positive
controls and production defaults; archive the completed task without launching
unrequested graph corrections or additional training. Relation: thickness study.

## 2026-11-11 — Separate extreme thickness, horizon and discrete moments

The user requests much thinner interfaces and a separate neighborhood study.
Extend epsilon*to.00375/.001875/.0009375, retaining.0075as an anchor and the
common cold10kSOAP schedule. Fixed128^3/delta.01is a resolution stress test:
the thinnestphi±.9transition spans only half a grid interval. At epsilon.001875,
compare delta.01/.015/.02with original weights and global interior second-moment
normalization. Add a512^3coordinate-grid/delta1.27/511 raw/normalized/localAD
matched set to distinguish co-refinement from changing radius on a fixed grid.
Do not normalize boundary rows individually or silently replace the old kernel.
Keep paired seeds42/43 and record actual cold states/samples, numerical failure
and optimization failure separately. No production default changes follow.

The old cubeFD512reference cannot resolve the new minimum convincingly. Build
an independent FP64radial latentBDF solution of the derived radialPDE, with
space/time/outer-radius checks; identify it as a far-field surrogate for the
cube Neumann problem, not an exact geometry equivalence. Cross-check against
the existing cube references and a newthin cube512/768solve before training.
Use geometry-only cube radial/angular quadrature rather than a sparse uniform
evaluation grid; no reference fields enter training. Newly stiff native graph
trajectories are not supplied until independently qualified, so no new native
error-floor claim is permitted. Relation: extreme interface/horizon study.

## 2026-11-11 — Interpret extreme-interface errors as finite-budget failures

The firstseed's extreme arms finish10k with finite states but50--73%pooled
errors; neither derivative method accurately evolves the front. Nonlocal's
smallerpoolederror does not improve the minimumwidth terminalerror. CPUloading
of actualmodels shows a common scale problem: reference latentcorrections
grow~1/epsilon to~189, whereas currentoutputheads remain bounded near29.
This is evidence for an optimization/coordinate-scale bottleneck, not an
intrinsic localADinstability or an impossibility of representing the solution.
Finish the predeclared32arm matrix without mid-run changes; preserve the
failed-accuracy outcomes and treat any outputscale control as a separate
follow-up. Relation: extreme-interface interiminspection.

## 2026-11-11 — Close the extreme-interface matrix without claiming stability gains

All32 cold10000-update arms and the final dense audit complete. Both seeds
show inaccurate front motion at epsilon<=.00375, despite finite monitored
states. Smaller nonlocal pooled errors at the two smallest widths coexist
with larger terminal errors; do not call this an accurate stability advantage.
Changing horizon, global moment normalization, or jointly refining coordinates
and horizon does not recover accuracy under the declared recipe. Fourfold
evaluation-point refinement changes minimum-width whole-field scores by less
than.028percentage points and exactly replays the saved fields, so diagnostic
resolution does not explain the large errors.

Archive the completed matrix and preserve its raw artifacts and production
defaults. The actual saved-head amplitude shortfall motivates a separate,
matched output-coordinate scaling control, not a conclusion that AD fails
intrinsically or that nonlocal differentiation is universally inferior.
No follow-up training or Git operation is started during this status report.
Relation: extreme-interface/horizon final validation.

## 2026-11-11 — Audit current PINO derivative controls before expanding them

The user closes the thin-interface direction and asks which other examples
can support useful nonlocal/local-AD comparisons. Separate fixed-case PINNs,
historical operator recipes and current selected PINOs. Existing local FEM/FV
references are not local-AD training controls. Prioritize the selected six-
particle corrosion recipe, then current rolling Electropolish; both have local
references and existing AD kernels. Extend explicit paired rolling-input
validation before attributing a difference to derivatives. Do not substitute
the particle no-config5s research preset for its documented six-particle350s
selection, which intentionally has an explicit configuration path.

Spinodal requires a qualified local reference and a deliberate scalar fourth-
order versus mixed second-order formulation comparison; its current native
reference alone cannot rank a local-PDE AD control fairly. Channel integral
derivatives retain explicit wall/outlet residuals, so this case tests derivative
efficiency rather than eliminating boundary losses. Local models may use
explicit normals, tuned boundary penalties and shared-space/time JVPs; do not
build an inefficient dense-Jacobian straw baseline. Keep IC/BC incompatibility
at t=0 explicit and preserve the original physical input family.

Measure accuracy versus wall time, boundary-region/interface error, memory and
online preparation separately on the current GPU. Operator construction cost
belongs to the nonlocal pipeline; a local production route should not be
charged for unused graph construction. No long training queue, default change
or Git action follows from this feasibility/inventory session.

## 2026-11-11 — Execute paired rolling particle and Electropolish controls

The user authorizes the plan and requests notification if a GPU change is
needed. Implement strict rolling method pairing for the current explicit
six-particle350s/width256/Adam20k recipe and Electropolish width96/Nt16/B8/
Adam10k. Use two paired runtime seeds, preserving physics, actual input draws,
network/optimizer and normalization; local AD adds the physically required
Neumann groups. Measure complete updates before launching a serial finite
queue on the current49140MiB RTX4090. Avoid changing model size or effective
batch to force a fit. Record cold compilation, warm updates, active memory,
evaluation and shared-pipeline preparation separately. Keep sparse key
checkpoints and full scalar histories within the available20GiB disk; no
deletion or Git action. Existing local-reference cohorts support the initial
matched study, with their reused-development qualification retained.

## 2026-11-11 — Qualify canonical controls and launch unchanged cold budgets

All four full-update resource arms and their actual-input/cold-state audits
pass on the current48GiB RTX4090. Short warm means are93.60/80.25ms for particle
NL/AD and43.44/28.21ms for Electropolish; active peaks20.43/11.19 and13.00/5.31GiB.
Keep the production model and effective batch unchanged; neither smaller
networks nor a GPU switch are required. Short probe accuracy is not a final
comparison, and these measurements do not support an assumed nonlocal speed
advantage. Preserve compilation/update/data-preparation/evaluation separation,
especially avoidable graph preparation retained in the paired AD harness.

Launch the finite eight-run seed-paired cold queue, particle20k andElectro10k,
with5k/final64local-target Electropolish anchors. Freeze numerical and owner
sources; verify direct bytes before each stage. Source/physics/input gates
fail explicitly rather than silently substituting a method. Relation: current
rolling PINO derivative-control task; owner pino-rolling-ad-cold-20261111-01.

## 2026-11-11 — Preserve the final input-audit failure in the completed comparison

All eight training arms and their local-reference evaluations finished. The
last Electropolish seed43 strict pair audit failed: recorded encoder images
differ by at most8.94e-7 and IC targets by1.252e-6, despite identical actual
condition coefficients, accepted counts, coordinates, times, cold states and
source bytes. Do not increase the audit tolerance after observing the result,
edit the raw failed journal, or call this pair bitwise matched. Preserve the
three strict passes and add an explicitly qualified supplemental report with
independent FP64 reconstruction of the prescribed inputs and saved-field error
recomputation. This reports completed training without converting a failed
acceptance gate into a pass. No new training or default change is authorized
by this status check. Relation: rolling PINO derivative controls.

## 2026-11-11 — Compare saved particle fields without selection or interpolation

For the requested physical-field gallery, use the first three development
geometries and the first completed strict pair (seed42, final20k), not the
best-error seed or samples. Reference saves only multiples of0.1 in normalized
time; choose0,.2,.5,.8,1 rather than interpolating to quarter times. Use the
original FEM triangles, common0..1phase scale and gray particle holes for all
three methods. Gouraud rendering is display interpolation only; metrics use
original nodal fields and volumes. Preserve the failed AD fields, including
their initial-condition error. No new inference, solve, training or promotion.
Relation: particle method field gallery.

## 2026-11-11 — Publish compact method comparisons with auditable provenance

The user requests convergence and physical-field comparisons in both example
READMEs. Add four curated PNGs in `assets/pino-comparisons/`, with a separate
1MiB-per-image/2MiB-total budget; preserve the existing six SOTA figures and
their budget. Render both seeds' histories, separating Electropolish4native
monitor curves from its64local-FD5k/10kanchors. Physical galleries use seed42
and the first three cohort samples, not a best-error selection. Show five
actual saved times and the original failed AD fields alongside reference.

Store direct paths, complete saved configuration snapshots, selected sample
identities/times, curve values, metric conventions, checkpoint/source paths and
CPU regeneration commands in repository manifests. Keep weights/raw fields
external and preserve the Electro43failed strict audit visibly; do not promote
a new default or overwrite the original failure. This is documentation and
saved-data rendering only, not training or Git publication. Relation: README
derivative-comparison figures.

## 2026-11-11 — Expand derivative controls to64case mean and standard deviation

User requests64test samples for both examples and explicitly chooses mean
plus standard-deviation shading. Reuse the existing Electro64localFD cohort
and5k/final fields, evaluate its saved initial states, and generate a fresh
particle64cohort before inference. Exclude all initial/installed geometries
from both particle seeds and the old development cases by canonical direct
parameters, without hashes. Keep physical coefficients and prior unchanged.
Use the established Gmsh/P1-lumped-FEM/SciPyBDF solver at h=.01/P256; check
h=.0075 with the same polygon on predeclared cases0/21/42/63 and half-step/
tighter tolerance on case0. These are CPU SciPy solves, not FEniCS/MPI jobs.
Do not overlap reference generation with JAX GPU inference.

Evaluate only saved checkpoints: particle0/5k/10k/15k/20k; Electro0/5k/10k.
Do not manufacture a dense64case history from former4case monitor curves.
Each curve/shaded band uses the same64casewise errors with sample std(ddof=1),
not a confidence interval or variation across seeds. Keep both seeds and the
Electro43pairing caveat. Store metrics at every checkpoint, final particle
fields for all64cases and only selected intermediate fields to limit disk use.
Preserve all original results and defaults; no training or Git operation.

## 2026-11-11 — Replace sparse convergence figures with final phase-error violins

User requests only one seed's final-weight phase-error distribution, no
convergence curves. Use seed42 for both examples because it is the first strict
input/state pair, not because of its error. Plot pooled physical phase L2
across the existing64common local-reference inputs: Electro10k and particle20k.
Use a linear percentage axis, KDE confined to the observed sample range,
all64points and median/IQR marks; record the explicit KDE/jitter settings.
Do not mix terminal/concentration metrics or other seeds in these plots or
the updated comparison tables. Preserve all prior evaluations and caveats in
the external archive and manifest. Replace README convergence assets with two
compact violin assets while retaining the physical-field sheets. No numerical
or default changes, new solves/inference, Git action or population guarantee.
Relation: final-checkpoint phase-error distribution presentation.

## 2026-11-11 — Use channel-normalized space-time error before sample averaging

Latest user steering supersedes the phase-only violin metric. Compute ordinary
Euclidean norms over each sample/channel's complete evaluation-point vector;
normalize each channel separately, then average physical phi and concentration
with equal weights. The violin retains one channel-mean value per sample;
the headline averages those64values. Keep the established full-horizon grids:
Electro101x51times21uniform snapshots, particle physical FEM nodes times11
uniform snapshots, including endpoints. Do not weight FEM nodes by volumes or
time snapshots by trapezoidal weights under this evaluation-point protocol;
explicitly distinguish it from previous particle physical-quadrature errors.
Recompute from saved fields rather than averaging incompatible archived scores.
This is a metric/presentation change, not a change to training or the PDE.
Retain seed42strict pairs and all previous observations/caveats in the archive.
Relation: final-checkpoint violin figures, replacing the earlier phase-only plan.

## 2026-11-12 — Define a shared publication plotting standard before redrawing

The user requests a documentation-only standard based on two supplied evaluation
notebooks. Adopt explicit Helvetica font paths, sans-serif mathematical text,
5–7 pt at final publication size, NPG colors, concise labels, and embedded-font
editable PDF with matching PNG previews. Preserve the notebooks' inward ticks,
thin axes, frameless legends and compact field layouts; reject their 9 pt
overrides, implicit math fonts and independently stretched comparison color limits.
Specify NPG categorical colors separately from explicitly named project-derived
continuous gradients rather than pretending the ten-color cycle is a quantitative
colormap. Keep the previously agreed per-channel full-space-time norm and sample
distribution reduction unchanged.

Require actual font-path/embedding/text-editability checks; a family name or a
PNG wrapped in PDF is insufficient. Missing Helvetica must be obtained from a
licensed source, never silently substituted or bundled into the public repository.
No fonts are downloaded or installed in this documentation task; system fontconfig
did not list Helvetica. Keep numerical data, checkpoints and existing images
unchanged. Add AGENTS/development/root navigation; retain external figure artifacts
and current repository size limits. Relation: publication plotting guidelines.

## 2026-11-12 — Leave continuous-field colormaps to each example

The user finds the continuous-field/error palette prescriptions too rigid.
Remove that subsection and its fixed NPG-derived color-node recipes, and scope
NPG to categorical curves/statistical plots. Keep basic comparable-field color
limits and reproducibility metadata without specifying a continuous cmap.
Reject a replacement repository-wide continuous palette: each example can
select an appropriate one. This supersedes the continuous-gradient part of the
preceding plotting-standard decision; typography, metrics and editable exports
remain unchanged. Relation: plotting-colormap-scope documentation correction.

## 2026-11-12 — Redraw only final violins with the notebook Helvetica asset

User requests both existing violin figures under the new plotting standard and
explicitly asks to download Helvetica rather than use a substitute. The user's
PI-CViT repository contains helvetica/Helvetica.ttf, the same directory referenced
by the supplied notebooks. Download it to /root/.local/share/fonts/pino, validate
family/TrueType glyph outlines/fsType, record the direct source, and keep the
font binary external. Font metadata reports Helvetica Regular, fsType0.

Preserve all256 seed42 final64case channel-mean scores, Scott KDE, point jitter
and linear-percent axes. Restyle only the distributions at85x65mm with6–7pt
black text, NPG red/cyan, thin inward ticks and concise titles. Export vector PDF
and matching RGB PNG; preserve physical-field assets byte-for-byte. Archive old
presentation before replacement. Check actual PDF objects/fonts/sizes and exact
score invariance; no new training/inference/solve or Git operation.
Relation: publication-violin-redraw.

## 2026-11-12 — Use compact log-ratio violins with quartile lines

User rejects the prior layout and supplies a compact shared-y notebook example.
Use adjacent case panels, shared log y, NPG filled violins and thin dashed
quartile marks; remove dots, mean text and percentage scaling. All256physical
sample errors and their reductions remain unchanged. KDE is fit to the raw
ratios before applying the log-axis transform, matching the supplied ordering;
keep support at the observed min/max rather than extending negative tails.
Use a shared0.008..0.45ratio range for the two current examples. This is not a
KDE fit in log coordinates. Keep5–7pt typography rather than the sample's9pt.

Provide a combined external PDF/PNG and replace the two existing individual
README PNGs with compact panels; preserve field sheets and all prior PDFs.
Update plotting guidance/captions to the new point/axis convention. No hidden
sample filtering, numerical or checkpoint change, training or Git action.
Relation: compact-log-violins, superseding the prior publication display choice.

## 2026-11-12 — Keep the compact violin examples in separate figures

Latest user steering explicitly requests two separate figures, one per example,
not a combined panel. Retain the notebook-style log-ratio/quartile design and
common y limits for comparability. Remove the unused combined-figure path before
rendering; export only two compact PDF/PNG pairs. This supersedes only the
combined-layout part of the preceding compact-violin decision.

## 2026-11-12 — Autoscale violin axes and avoid cutting off positive KDE tails

User requests automatic ylim and questions the flat ends. Previous KDE was
hard-truncated at observed extrema while density remained nonzero. Remove all
manual y limits/tick positions. Fit Scott KDE to natural-log errors and extend
three bandwidths past log extrema; exponentiate the support for plotting on
automatically scaled log axes. Width represents density per unit log-error,
with within-case area normalization. This explicit change avoids extending a
raw Gaussian KDE into negative errors and does not alter any sample metric.
Do not manually force density to zero for a decorative pointed end. Record
actual limits as outputs, all tail/bandwidth settings and the density coordinate.
Supersedes the prior raw-KDE/common-range presentation only; retain two figures.

## 2026-11-12 — Identify violin examples by filenames and captions

At the user's request, omit example-name titles from the two separate violin
figures. Keep case identifiers in PDF/PNG filenames and README context. Reclaim
the unused title margin while retaining the same physical size, labels, data,
KDE and automatic y limits. Archive the prior presentation externally. Reject
changing scores or numerical experiments as part of this presentation update.
Relation: title-free-violins; current-turn commit and push are authorized.

## 2026-11-12 — Preview predicted phase with reference contours and local-in-time errors

For the Electropolish main-figure redesign, retain the selected rolling 10k
checkpoint and predeclared samples 0/21/42/63. Display predicted phase at five
actual saved times, with reference phi=0.5 dashed contours and a shared scale.
Each panel error is the unweighted spatial relative L2 for phase at that time,
not the channel-averaged space-time metric of the violin. Smooth only the field
display by bilinear interpolation; calculate norms and contours from original
nodal fields. Rasterize fill only, leaving text/contours editable vector objects.
Produce external previews and explicit reproduction metadata before replacing
the curated image. No new solves, inference, training or Git action.
Relation: electropolish-main-figure preview requested by the user.

## 2026-11-12 — Use 170 mm publication width and compact field annotations

User confirms 170 mm (A4 minus two 20 mm margins) for large field galleries.
Render at this physical width, not by scaling an already typeset larger image.
Use coolwarm for this Electropolish figure, omit its reference legend and tighten
spacing. Center the single colorbar on the combined physical-panel extent and
put its variable above the bar. Typeset scientific errors with multiplication
signs and raised exponents while retaining the explicit 5 pt minimum for
superscripts. Same data and metric; preserve previous preview externally.
Relation: electropolish-main-compact; no Git action or README promotion.

## 2026-11-12 — Separate Electropolish model agreement from irreversibility

Raw saved PINO and independent local/native references show substantial local
phase increases, including crossing from below to above phi=0.5. Existing
FD201/FD401 and time-refinement checks retain this behavior. The implemented
Allen–Cahn/KKS gradient flow permits both signs of phi_t; the tanh map only
bounds phi. At an interior valley witness, the interfacial-energy contribution
overcomes a negative chemical dissolution term. Total diffuse solid area still
falls at all saved times in all64inputs. Therefore do not describe low L2 or
agreement among solvers as proof of dissolution-only physical validity.

Record this model limitation and preserve the actual arrays/figures. Reject
clipping predictions, adding phi_t<=0, or tuning coefficients silently: any
unilateral kinetics or physical recalibration changes the model and requires
its own derivation and regenerated reference. Do not claim all corrosion is
irreversible; the intended anodic dissolution-only regime needs explicit
physical assessment. Relation: electropolish-monotonicity; no Git action.

## 2026-11-12 — Preview particle corrosion with the same phase-gallery conventions

Use the accepted width256/20k six-particle350s main-figure checkpoint, all four
predeclared development inputs in saved order, and independent local P1 FEM
references for contours and instantaneous nodal phase errors. Retain the
user's170mm/coolwarm/editable5–7pt style. Show actual saved times0/.2/.5/.8/1:
the existing references do not contain .25/.75; do not invent those snapshots
by temporal interpolation. Reuse the original physical triangles, with gray
ceramic interiors and vector boundary/interface lines. Metrics use equal node
weights, following the current plotting convention; independently verify the
historical volume-weighted metrics only as a source-identity check.

Keep the existing native-reference README image until preview review. Do not
silently switch to the newer derivative-control checkpoint/cohort. Preserve
direct provenance and external PDF/PNG. No new inference/solve or Git action.
Relation: particle-corrosion-main-figure.

## 2026-11-12 — Spinodal publication preview uses RdBu_r and raw cell errors

At the user's request, use RdBu_r with a shared symmetric[-1,1]phase scale,
four first reserved inputs1024–1027in saved order and the accepted50kcheckpoint.
Show actual dimensionless times0/.75/1.5/2.25/3 and native-reference phi=0
contours. This is not the historical error-ranked three-row selection or a
local-FEM comparison. Preserve the170mm/5–7pt/eq-aspect publication layout.

Both fields are cell-centered; reconstruct display vertex values by positive
incident-cell area weights and interpolate only on the original physical
triangles. Analytic circle masks exclude hole interiors. Calculate each
instantaneous relative L2 from equally weighted original cell-center values,
not interpolated vertices/pixels or the old volume-weighted pooled score.
No new inference/solve, metric-driven sample selection, numerical defaults,
README-image replacement or Git action. Relation: spinodal-main-figure.

## 2026-11-12 — Four-input two-phase gallery preserves the full channel scale

Use the accepted20k NS–CH model, one nominal development geometry plus all three
predeclared reserved geometries, with local mixed-FEM zero-interface contours.
The four rows are not four unseen cases. Show actual saved times0/1.5/3/4.5/6,
physical mapped coordinates and complete4:1channel extent at equal aspect;
do not shift droplets or stretch/crop geometry to increase apparent agreement.

Choose PuOr and shared[-1.2,1.2]limits to include the saved phase overshoots
in both prediction and reference, rather than silently saturating at[-1,1].
Use original mapped96x40queries with Gouraud display; scores remain equal-node
instantaneous phase norms. Reuse the170mm/editable5–7pt/scientific-label style,
gray solid-wall regions and vector reference/wall curves. No new numerical
solutions, defaults, curated-image replacement or Git action.
Relation: channel-main-figure.

## 2026-11-12 — Replace channel PuOr preview with icefire

User rejects the initial PuOr appearance and explicitly selects icefire.
Use Seaborn's exact icefire colormap; retain shared[-1.2,1.2]limits,
all four inputs/times, raw errors and170mmphysical layout. Preserve the prior
PuOr PDF/PNG externally. This supersedes only the palette part of the preceding
channel-main-figure decision; no numerical or sample-selection change.
The plotting environment lacks Seaborn/Pandas: extract the256RGBentries from
the0.13.2wheel and preserve its BSD license in scripts/colormaps/icefire.json.
Matplotlib reads this explicit table, avoiding new runtime dependencies or
an approximate substitute palette. No package installation in the project.
Because icefire is dark at phi=0, use white reference dashes for contrast.
This changes only contour visibility; actual contour coordinates stay identical.

## 2026-11-12 — Reversed channel palette and explicit normalized display time

User requests icefire_r and asks about nondimensional time. Preserve the earlier
icefire preview and create a separately named icefire_r figure/specification.
Reverse the exact licensed LUT, retaining white reference contours and all
field/norm values. Label the five existing model snapshots by t/T with T=6:
0, .25, .5, .75, 1. This is a display-coordinate change, not a new simulation.
Network temporal features already use t/T, while physical-time JVP and FEM/PDE
use original model time. Do not call the saved time seconds without a physical
calibration, or confuse network input normalization with complete PDE
nondimensionalization. Relation: channel-icefire-reversed.

User then requests the compact t* notation rather than t/T on each panel.
Use t*=t/T in provenance; draw t* with editable sans-serif spans and a 5 pt
superscript. Numerical snapshots and normalization are unchanged.

## 2026-11-12 — Proposed combined 3D/slice Melting publication layout

User asks how to present Melting and suggests 3D shapes plus spatial slices.
Recommend paired rows per sample, five actual normalized times0/.25/.5/.75/1:
matte orthographic predicted phi=0 surfaces above, fixed near-midplane predicted
phase slices with native-reference zero contours below. Three samples give a
six-row main figure; retaining four would give eight rows. This is a design
recommendation, not an approved sample-count change or executed redraw.
Keep equal XYZ scales and identical cameras/limits through time. Avoid overlaying
two opaque 3D surfaces or drawing prescribed shrinking ellipsoids in place of
predictions. Surface color is decorative constant shading, not a phase colorbar.
Use one shared phase scale for slices; label instantaneous whole-volume phase
errors on the existing original diagnostic points, not a slice-only norm.

Existing 3D meshes are the historical fixed5kmodel; use the selected rolling10k
checkpoint for any new figure. Current saved predictions contain24^3diagnostic
queries; references additionally preserve128^2near-centralXYslices at
z*=64/127, five times. Dense current-model inference is needed for surfaces
and slice predictions, but these views do not require a new reference solve.
An optional exactly centered or arbitrary sample-centered slice would require
additional reference exports and is not assumed available. No new numerical
work or Git operation. Relation: melting-main-figure-design.

## 2026-11-12 — Execute the approved Melting paired-row publication figure

User approves the preceding design. Retain the previously randomly selected
trio5/9/2 and actual t*=0/.25/.5/.75/1. Infer the current rolling10k model on
128^3queries for phi=0 surfaces and on the exact existing native-reference
slice planez*=64/127. Use original24^3diagnostic fields for instantaneous
whole-volume phase errors, independently replayed against the checkpoint.
Keep a fixed orthographic view/equal physical scales and matte ice-blue
surfaces; choose RdBu[-1,1] for shared slice colors, with dark dashed native
reference contours. No geometric smoothing or rescaled ellipsoid model.
Export170mmPDF/PNG with editable text/vector interfaces and raster field layers;
retain old models/figures. No new reference solves, training or Git operation.
Relation: melting-main-figure.

## 2026-11-12 — Publish approved phase galleries before horizon/grid experiments

User approves all five main figures and explicitly authorizes commit/push,
then requests fixed-interface-thickness PINO horizon/particle-density controls.
Publish only final PDF/PNG pairs in assets/pino-main plus plotting/provenance
support; retain original figures as historical references and raw fields/weights
externally. The five-pair collection has an explicit9MiBbudget, each file<2MiB;
this is separate from the existing curated6PNGbudget. It is a justified final
paper-artifact collection, not a general allowance for experiment images.
Do not include pending unrelated Melting thin/extreme implementation in this
figure commit. Start the new numerical study after the authorized push.
For the study, retain the agreed complete-space-time per-channel normalization
and equal channel average before64-input mean/sampleSD. Use one common local
reference independent of training horizon, and final10kweights rather than
best-checkpoint selection. Relation: pino-main-publication-horizon-study.

## 2026-11-12 — Separate horizon, density and coupled-refinement controls

Use9uniqueElectropolish cold10kcontrols at fixed physical interface thickness.
Compare fixed h=.01 with delta=.015/.02/.03/.04, fixed delta=.02 with Nx101/151/201,
and fixed delta/h=2 with Nx51/101/151/201 (rectangular isotropic grids). Keep
width96/Adam/B8/Nt16/core256/rolling32, one paired seed42; do not tune by test error.
Use common localFD64targets on the published21uniform evaluation times. Preserve
the existing strict same-graph loader; add an explicit separate-monitor option
for this study only. Native6monitors never become training labels or headline
reference. Raw cubic normalization is unchanged: the measured1.5ratio moment
gain0.8877is part of the discretization under study, not corrected away. Rejected
per-arm target solvers, which would hide local/nonlocal bias. Relation: active
pino-main-publication-horizon-study.

## 2026-11-12 — Cap fixed-horizon density by measured GPU capacity

Before any cold10kresults, Nx201/delta.02exceeded the48GiB4090capacity on two
actual probes (default then95%JAXquota). Replace only that arm with Nx129/delta.02,
retaining Nx151/delta.02and Nx201/delta.01. Fixed-horizon particle counts become
5151/8385/11476; all9arms retain identical B8/Nt16/optimizer/network. Prefer this
pre-result matrix revision to changing accumulation/batch just for one arm or
requesting a GPU swap. Both failures remain recorded under the...-01study root;
final matrix lives under...-02. Relation: pino-main-publication-horizon-study.

## 2026-11-12 — Retain final-step horizon results and qualify density nonmonotonicity

All9cold10k/64local-reference controls are complete. Report mean/sampleSD of
per-sample channel-averaged space-time L2. Best20301/delta.01gives0.017281±0.007398
versus newcold5151/delta.02baseline0.023159±0.006130. Keep the a-priori final-step
rule even when Nx129/delta.02worsens on its late native4monitor. Do not substitute
9k, interpret the nonmonotone density curve as a pure quadrature result, or claim
new SOTA defaults from a single initialization. Four local-grid refinement cases
preserve ranking; they are not64fine-grid references. Store scalar results and
direct paths in the repo, leave generated PDF/PNGand fields externally, update
the example README and archive the complete task. No retraining or Git action.
Relation: pino-main-publication-horizon-study.

## 2026-11-12 — Add a fixed20301particle horizon-ratio sweep

User requests a fixed-particle delta/hcontrol. Choose201x101(h=.005)and ratios
1.5/1.75/2/2.25/2.5/3. Reuse prior completed ratio2by explicit run path; cold
train the other five from its saved scheme/config and shared seed42, then use
the same final10k/64local-reference metric. Do not reinitialize from trained
weights or rerun identical baseline work. Ratio4is excluded by the prior
measured memory failure, before any new results; probe ratio3rather than
changing B8/Nt16/core256for individual arms. Preserve raw cubic quadrature,
production defaults and prior plots. Relation: electropolish-fixed-particle-horizon-ratio.

## 2026-11-12 — Share publication main figures with the report website

User requests dark-gray ceramic interiors and the current README galleries on
the website while the ratio queue runs. Change only the ceramic fill to #555555,
preserving the light-gray external output and numerical fields. Use the approved
`artifacts/pino_main_figures.json` collection for website PNG/PDF copies, correct
all five captions, and trigger Pages on changes to that collection or manifest.
Reject separate website rerenders and the previous historical `assets/pino`
copies: they drifted from the accepted README figures. CPU presentation work
does not alter the active experiment or authorize Git history operations.
Relation: side work in electropolish-fixed-particle-horizon-ratio.

## 2026-11-12 — Use medium-gray ceramic fill with dark outlines

After viewing the #555555 preview, the user requested a lighter ordinary gray
and dark-gray/black outlines. Use fill #A0A0A0, edge #333333 and 0.45 pt edges;
keep all field colors, interfaces, labels and source data unchanged. Retain
both previous previews externally. This supersedes the dark-fill styling above,
not the shared website asset pipeline or experiment plan.
Relation: figure/site side work in electropolish-fixed-particle-horizon-ratio.

## 2026-11-12 — Publish only the verified figure and report update

User explicitly approved commit, dev-to-main merge, push and Pages deployment
for this figure/README/website change, excluding the running experiment code.
Stage only the publication assets, their provenance, report sources/workflow,
and this task's records. Keep unrelated numerical experiments and prior pending
research edits local. Verify the deployed assets against the approved files.
Relation: ceramic-main-website-sync; background ratio queue remains active.

## 2026-11-12 — Verify the published main figures by live file identity

Pages run43149212058 successfully deployed main b85da60 after content commit
6b7a889. Independently fetched all9liveHTML pages and10PNG/PDFassets and compared
their bytes with the inspected local build; all match. Record the direct URLs,
sizes and check time, archive the completed presentation task, and leave the
ongoing horizon experiments uncommitted. No further figure or numerical change.
Relation: ceramic-main-website-sync.

## 2026-11-12 — Preview material-aware Electropolish setup artwork

User requests gray metal, blue electrolyte, located IC/BC labels and minimal
text, first for Electropolish. Reuse the three existing prescribed six-mode
profiles without changing their amplitudes or inventing evolution. A large
initial cross-section and two smaller alternatives show the conditioning family.
Use editable vector material regions and Helvetica text with a matching PNG;
retain published schematics until preview review. Describe side closure as no
flux rather than claiming exact pointwise Neumann satisfaction by a finite graph.
This is concurrent presentation work, not a switch of the active ratio study.
Relation: electropolish-material-setup-preview.

## 2026-11-12 — Simplify the Electropolish setup after PDF annotations

User removes the two alternative panels and the top heading, replaces the
interface callout with "Randomly generated" / "initial interface", and requests
partial-derivative labels on both side walls. Delete only the selected initial
concentration phrase, retaining its formula within the metal region. Crop to
132×70mm while retaining the same physical panel size, gray/blue materials and
main input. Use display fractions at7pt to avoid undersized mathematical glyphs.
These are continuum BC labels, not a new claim of exact graph boundary traces.
Preserve v1 exports/renderer externally; no promotion or Git action.
Relation: electropolish-setup-annotation-revision.

## 2026-11-12 — Reduce schematic footprint while retaining readable type

User finds the132×70mmElectropolish setup oversized relative to its labels.
Recompose at100×58mm with a74×37mmphysical panel and all labels7pt, retaining
the same gray/blue materials, main profile, BCs and two-line interface wording.
Do not scale the entire old PDF, which would shrink the text, or exceed the
publication guide's7ptlimit. Preserve the v2 files and renderer externally.
Relation: electropolish-setup-compact-type; concurrent ratio queue unchanged.

## 2026-11-12 — Distinguish three materials in the ceramic-corrosion schematic

User requests the next setup schematic and a color recommendation. Preserve
gray metal and light-blue electrolyte from Electropolish; use warm ivory with
dark outlines for impermeable ceramic, so it is not confused with either the
matrix or liquid. This is a material schematic palette, not a change to the
approved physical-field colormap/gray holes. Use the first already-prescribed
six-particle layout, actual semicircular initial pit and narrow opening. Only
that opening has phi=c=0; all other walls are closed. Use mathematically
equivalent phi_n=c_n=0 labels with the equivalence documented in the task.
Relation: particle-material-setup-preview; no numerical or Git change.

## 2026-11-12 — Share warm-ivory ceramic between setup and main fields

User now requests the schematic's #EFE7D9 ceramic in the physical-field main
figure too, superseding its previous gray-fill choice. Preserve the dark outline
and all numerical data. Delete only the schematic's English closed-wall scope
label, retaining the mathematical BC. Update shared README/website main assets
and captions locally; no current-turn Git/publication authorization.
Relation: ceramic-ivory-figures; active numerical study unchanged.

## 2026-11-12 — Move initial concentration explanation out of schematics

User will explain c=h(phi) in the paper and requests removing it from both
Electropolish and ceramic-corrosion material diagrams. Delete only those
rendered labels; retain all BCs, material colors and layout. Preserve previous
exports and reproduction sources. Relation: setup-remove-concentration-labels;
no physics/default/site/Git change.

## 2026-11-12 — Show generic two-phase materials in a channel setup

Use pale-blue carrier, muted orange droplet and gray hatched solid walls for
the requested channel setup. Do not assign oil/water names to the matched-
property NS-CH model. Preserve one real random-wall input,4:1aspect and fixed
initial disk; arrows show forcing direction only. Label actual traction BC,
not a pressure Dirichlet surrogate, and distinguish inlet mu=0 from wall/outlet
normal-gradient data. Preview only; no field recoloring or Git operation.
Relation: channel-material-setup-preview.

## 2026-11-12 — Show fixed spinodal fluctuations with random impermeable holes

Use the first existing prescribed two-hole geometry and the production fixed
initial ten-mode function in the new material-aware setup. A soft blue/orange
field denotes signed initial fluctuations, not saturated evolved phases. Keep
hole interiors white with gray hatched wall bands and a matching outer ellipse
wall; only the holes vary. Record continuous display limits and exact function
source. Neutral/no-flux BC labels denote continuum data, not exact finite-horizon
pointwise traces. Relation: spinodal-material-setup-preview; preview only.

## 2026-11-12 — Shorten and anchor spinodal schematic leaders

User notes incorrect arrow positions/lengths. Place the hole caption between
the actual holes with short leaders to their rims; shorten the initial-texture
leader and give the BC label a visible leader to the lower-left outer wall.
Crop the now-unused right margin without scaling physical geometry or7pttext.
Preserve earlier exports. Relation: spinodal-setup-arrows; no numerical changes.

## 2026-11-12 — Depict melting as one three-dimensional initial ice body

Use the third previously prescribed ellipsoid for visible axis asymmetry;
selection is illustrative, not based on prediction accuracy. Ice-blue shading
and thin surface curves give volume; pale water and a cube wireframe distinguish
material from computational boundary. No temperature/heat-flow labels because
the case solves driven Allen-Cahn only. Preserve physical center, axes and
rotation with an orthographic equal-scale projection. Relation:
melting-material-setup-preview; preview only, no numerical or Git change.

## 2026-11-12 — Align melting labels and shorten boundary leaders

User requests arrow length/position adjustment. Aim the initial leader toward
the exact upper-right projected ellipse, and use a shorter diagonal BC leader
to the cube edge. Keep camera, geometry, materials and type unchanged; record
annotation positions explicitly for reproducibility. Preserve previous exports.
Relation: melting-setup-arrows; preview only, no numerical or Git change.

## 2026-11-12 — Promote approved material setup PNG/PDF pairs

User requests replacing the five example README setup images and retaining
paper PDFs. Store one final PNG/PDFpair per case in assets/pino-setups, reuse
the explicit manifest-based asset copier and record each source/style/receipt.
Keep legacy SVGs for existing historical references. New ten files total about
1.4MiB under a separate2MiBbudget; no raw outputs or duplicate previews enter
Git. Align local website setup assets/captions with README sources. No current-
turn Git or live deployment authorization. Relation: material-setups-readme-publication.

## 2026-11-12 — Publish the approved material setup collection

User explicitly authorizes commit, push and GitHub Pages synchronization.
Publish the five final setup PNG/PDF pairs and their documentation, rendering
sources, provenance and website integration, including the accepted ivory
ceramic main styling. Stage presentation-only README and memory changes so
unrelated horizon/thickness experiments remain local. Use dev commits and
regular main merges, push only main, and verify both the exact deployment run
and served files before reporting success. Relation: material-setups-pages-release.

## 2026-11-12 — Verify and archive the material setup Pages release

Content 79d49ab was regularly merged/pushed as main 3778e3d. A clean temporary
worktree allowed publication without disturbing overlapping uncommitted research
hunks. Pages run43163004937 succeeded, and all nine live HTML files plus twenty
PNG/PDF assets match the inspected build byte-for-byte. Preserve direct URLs,
sizes, UTC check time and deployment identity in a compact receipt; publish the
archived completion record without another website change. Relation:
material-setups-pages-release.

## 2026-11-12 — Retain the final fixed-particle horizon-ratio result

All six201×101-grid arms have final10k/64local-reference results. Ratio2gives
mean0.017281±0.007398; ratios1.5/1.75/2.25/2.5/3give0.05052/0.02907/0.02723/
0.02341/0.02476, with warm updates34–87ms. Report the a-priori final weights,
not a selected earlier checkpoint. Preserve sampleSD shading and distinguish
raw kernel quadrature diagnostics from total PINO error. Single matched
initialization and unequal halo FP32 execution do not establish population
optimality; no default promotion or retraining. Archive the completed study,
retain direct per-sample/config/weight paths and show the existing verified
PDF/PNG. Relation: electropolish-fixed-particle-horizon-ratio.

## 2026-11-12 — Plot horizon/density experiments as cost–error bubbles

User supplies a cost/error visual reference and requests color by particle
count and size by horizon. Combine14unique final10k runs, deduplicating the
shared20,301/delta.01baseline by direct run path. Use full cold training process
seconds from the owner journal, not warm update time or time-to-target; exclude
the separate64-case evaluation and reference generation. Circle area is linear
in actual delta, not delta/h. Lines follow delta order with no smoothing;
single-point groups remain singletons and±1sampleSD is retained. This is a
parameter sweep, not a convergence trace or an added AD benchmark. Relation:
electropolish-cost-error-bubbles.

## 2026-11-12 — Retain measured costs and sample spread in the combined plot

The completed figure contains14unique runs and5particle groups. Use both
log axes with automatic limits and raw error ratios. Circle area is linear
in delta; retain actual clock positions even when neighboring settings have
nearly identical/nonmonotonic durations. Two singleton groups use vertical
sampleSD bars; connected groups use light sampleSD shading. No artificial
benchmark star, smoother or time jitter.170×95mmPDF/PNG validated against
896sample scores and owner timings; preserve previous figures and leave new
outputs external pending feedback. Relation: electropolish-cost-error-bubbles.

## 2026-11-12 — Simplify to two grids with four matched horizon ratios

User requests2–3curves with exactly four settings each and means only, allowing
fixed delta or fixed delta/h and authorizing missing experiments. Choose5,151
and20,301particles with delta/h1.5/2/2.5/3before seeing a new result. Relative
support is comparable across grids and avoids the known finest-grid ratio4
memory failure. Reuse seven completed arms; cold train only5,151/delta.025with
the frozen source scheme, final10kweights and same64local evaluation. Encode
circle area by delta/h with four common legend sizes; retain actual delta in
provenance. Do not pick sparse settings by error or fabricate a third curve.
Preserve the older figure and record mean-only as the user's explicit override
of the earlier SD-band request. Relation: electropolish-two-curve-cost-error.

## 2026-11-12 — Complete the missing ratio2.5control and mean-only plot

The predeclared5,151/delta.025cold10k run finished with64sample channel-mean
error0.0304654. Full cold process806.109s, separate evaluation29.868s; same GPU
model/memory/driver and paired initialization/full sampling checks pass. Retain
this final result and the seven preselected existing models. Mean-only plot has
exactly two curves/four points each, area proportional to delta/h, no SD fill,
no jitter and no synthetic smoothing. PDF/PNG and512sample/encoding checks pass;
old full plot remains intact. Record both actual delta and ratio to avoid
confusing the changed size encoding. Relation: electropolish-two-curve-cost-error.

## 2026-11-12 — Add the middle grid and four explicit marker-size levels

User requests a third approximately10k-particle curve and stronger markers.
Choose the existing151×76grid(11,476particles), reuse its ratios2and3, and
predeclare two cold10k controls at ratios1.5and2.5. Use the frozen same-grid
ratio2recipe and common64local evaluation; run serially so process times are
comparable. Plot all12preselected means. Assign NPG C0/C1/C2 by ascending N;
explicit diameter levels5/8/11/14pt replace area-linear sizing, with the four
ratio values shown in the legend. White edges~1pt and thicker lines implement
the requested appearance without shifting measured coordinates or errors.
Preserve previous exports. Relation: electropolish-three-curve-cost-error.

## 2026-11-12 — Complete the three-grid mean-only cost–error figure

Both predeclared11,476-particle controls completed: ratio1.5mean0.049555,
539.068s; ratio2.5mean0.023821,842.954s. Same frozen recipe/GPU, byte-identical
cold states and all10000same-grid draws pass, with128saved-field sample norm
replays. Retain all12selected final models and actual timing positions; no
outcome-based omission, smoothing or jitter. Middle-grid ratio2.5is slightly
better than2in this one seed, so avoid a universal ratio2optimum claim.
Use requested NPG C0/C1/C2, four ordinal circle diameters5/8/11/14pt, white1pt
edges and1.4ptlines.768sample means/PDF encoding and old-plot reproducibility
verified; sources and previous exports preserved. Relation:
electropolish-three-curve-cost-error.

## 2026-11-12 — Embed the approved three-grid cost–error result

User accepts the figure and requests it in the corresponding example README.
Copy the final PNG and editable PDF byte-for-byte into `assets/pino-studies/`,
with relative README links and a compact direct-source publication record.
This keeps the approved118,285-byte pair portable without copying raw arrays,
weights or old variants. Reuse the existing result table and plotting receipt;
do not redraw or change metrics/defaults. No Git/Pages action is requested.
Relation: electropolish-cost-error-readme.

## 2026-11-12 — Unify architecture and physics training in a master figure

User requests a master illustration in the supplied paper-diagram style.
Keep the actual learned architecture unchanged: regular patch self-attention;
irregular pointwise lifts and two separately normalized spatial context reads;
then time FiLM in each decoder hidden layer. Show background geometry/operator
preparation and rolling core/halo pools as data preparation, not reference
solves. Separate nonlocal spatial derivatives from time JVP and parameter AD.
Label preconditioning, causal weighting, balancing and Adam/SOAP as case-dependent
options rather than a single mandatory recipe. Use a reproducible vector drawing
with Helvetica5–7pt at170mmwidth, NPG accents, PNG/PDF/SVG exports; preserve the
previous diagram. No numerical change or Git/Pages publication. Relation:
pino-master-figure.

## 2026-11-12 — Complete and locally integrate the master figure

The170×150mmseven-panel figure retains audited architecture ordering and
case-dependent strategy labels. Use the same curated PNG in README/report to
preserve typography in browser previews, with editable PDF/SVG downloads.
Only three illustrative textures are raster; all text/arrows/nodes remain
editable. Source, assets and local build match,5–7ptembedded fonts and separate
label-edit probes pass, and desktop/mobile rendering has no overflow. Preserve
the previous SVG and freeze rendering/implementation inputs externally. Total
artwork862,647bytes; do not add raw fields or weights. Local Pages trigger now
covers architecture assets; no Git or live deployment authorized. Relation:
pino-master-figure.

## 2026-11-12 — Publish the accepted architecture/training master figure

User explicitly authorizes commit and push. Publish the figure, reproducible
renderer/specification/receipt, matching README/site changes and relevant
memory only. Select documentation hunks so unrelated numerical experiments
and their result sections remain local. Verify the exact staged tree, use the
documented dev commit / regular main merge / main-only push workflow, and
confirm the push-triggered Pages deployment and served files. A temporary clean
main worktree may handle overlapping local documentation without stash/reset.
Relation: pino-master-pages-release.

## 2026-11-12 — Verify master-figure publication

Contentfd7ed85was regularly merged and pushed asmainf88709c. Pages run43181750462
succeeded; all9liveHTMLpages and3architecture assets match the inspected build
byte-for-byte. Store direct deployment/URL/size evidence in
`artifacts/pino_master_pages_validation.json`, archive the completed release
and publish its documentation-only verification. Fifty unrelated files remain
byte-identical. The next user-authorized goal is unified rolling core/halo
sampling; keep its new research work separate from this release. Relation:
pino-master-pages-release.

## 2026-11-12 — Audit complete support before unifying rolling cores

The new user goal explicitly authorizes cross-example rolling core/halo
experiments. Retain all encoder context and explicit boundary-loss queries;
near-wall PDE targets are a separate volume stratum, not extra boundary tokens
or a substitute for Neumann conditions. Earlier ceramic50/50 and channel8-tile
controls failed at their recorded budgets, so do not repeat/promote them blindly.
Test lower-variance spatial coverage with unchanged physical quadrature:
stratified inverse-CDF draws of area-weighted local groups, optionally split
between the actual wall band and bulk. Keep complete halo and fixed capacities.
Compare against measured full/scatter/tile controls and retain failed outcomes.
Spinodal's dense resolvent and global mass projection force global dependence;
a row-sampled loss is mathematically valid but is not automatically a sparse
network evaluation. Quantify this limitation before changing its formulation.
No default or further Git publication is authorized by the research goal.
Relation: pino-unified-rolling-core-halo.

## 2026-11-12 — Keep Spinodal dense support explicit in row diagnostics

Exact mass projection uses all physical nodes, and the stable residual metric
is dense. An opt-in data-level diagnostic samples only the output rows of that
metric; keep every input column and all physical queries. Full-cover loss and
parameter gradients agree, and averaging every one-row result with physical
volume probabilities recovers the same full gradient. This does not establish
a compact halo or accuracy benefit. Measure its time separately before exposing
any new training default. Channel/ceramic candidates instead retain complete
sparse spatial supports with explicit quadrature weights; no PDE change.
Relation: pino-unified-rolling-core-halo.

## 2026-11-12 — Test a conservative potential before truncating Spinodal support

A sampled dense resolvent row still touches the full graph. To investigate a
true compact route without sacrificing exact discrete mass, derive an auxiliary
coordinate chi with phi=phi0+alpha*D*chi, alpha=epsilon^2/beta and chi(t=0)=0.
For the existing positive regional D, train Rchi=chi_t+M*mu/alpha, with unchanged
mu=beta*(phi^3-phi)+epsilon^2*D*phi. Then Rphi=alpha*D*Rchi and volume mass is
exact because v^T*D=0. Conversely, any original trajectory admits
chi=-(M/alpha)*integral(mu,dt); the spatial constant gauge changes no phase.
This is a different output coordinate/loss norm, NOT a truncation of the old
stable resolvent or a proof of improved optimization. It needs exactly two
operator hops for core chemical potentials. First check independent matrix
identities, full/compact fields and parameter gradients; only then consider a
cold pilot. Keep original full-field SOTA and the row-only diagnostic intact.
No evolved fields enter conditioning or the new sampling proposal.
Relation: pino-unified-rolling-core-halo.

## 2026-11-12 — Isolate coverage and wall allocation in ceramic controls

Predeclare area-random, physical-coordinate CDF-only and CDF with64wall/192bulk
cores, each cold20k with the same seed42, fixed geometry/IC/BC inputs, Adam
schedule and actual time/geometry streams. Use the existing64local reference
cohort only for final inference, excluding all its geometries from training.
Do not equate the new25%wall allocation with the earlier failed50%allocation,
or promote a sampler from60-step resource results. Serial ownership prevents
GPU overlap; final checkpoints, norm components and paired-stream audits are
retained. Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Qualify compact CH coordinates before long training

4096real-geometry core payloads preserve exact two-hop phase/chemical rows;
the128-core/two64-row/local-cell candidate queries a median47%of physical nodes
with a wall/bulk split. This measures support, not neural accuracy. Add an
explicit conservative_potential/identity research selector to canonical train.py;
retain the old dense-metric/default branch. Known-input geometry workers omit
the unneeded dense metric only for this selector. Background spatial pools
retain complete stencils/context and invalidate on geometry changes; overflow
raises instead of truncating or biasing geometry draws. Predeclare resource
probes then full/compact cold5k pilots before any promotion. Channel receives
three same-budget cold20k controls (bulk512/wall512/full), retaining20kLR and
explicit six-time blocks on this49GBcard. Results may reject either candidate.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Bound support and avoid unused spatial-pool construction

All two-group closure unions on1032existing plus64fresh input-only Spinodal
geometries require at most428inner/952query rows (wall419/940), within512/1024.
This is a finite-cohort upper bound, not a guarantee for every future geometry;
runtime overflow still raises. CPU measurement found eager four-set preparation
cost0.23s per16geometry batch. Build only the actually selected deterministic
set and reuse the geometry partition until replacement.90payload arrays match
the frozen eager implementation across epoch/installation boundaries; observed
CPU batch cost falls to0.029–0.054s. Preserve per-set seeds, weights and complete
halos. No final GPU speed/accuracy claim follows. Replace the empty waiting
accuracy scheduler (no child or completed stage) to insert the two missing
regular-domain resource probes; the live ceramic owner is untouched. Relation:
pino-unified-rolling-core-halo.

## 2026-11-12 — Save the research checkpoint without promoting unfinished trials

The user explicitly requests commit and push. Include pending source, focused
tests, completed horizon/thickness study records and the approved compact
cost-error PDF/PNG, plus the opt-in rolling-sampling research and exact resume
state. Keep weights, raw fields, logs and alternate figures external. Preserve
current defaults and active serial jobs. Validate changed numerical paths on CPU
and inspect the staged tree, then commit on dev, merge normally into main and
push main only. This checkpoint does not certify accuracy of unfinished trials.
The new ceramic area control's same-seed discrepancy remains an open diagnosis;
do not explain it as a sampling benefit or an initialization difference.
Relation: pino-unified-rolling-core-halo.

## 2026-11-12 — Isolate execution noise before interpreting ceramic sampling

The successful historical and failed new seed42area controls have identical
cold state, all time/slot/draw/version arrays, initial/final input banks and399
physical refresh events. Actual old cores match initial-bank replay for50steps.
The loss/network/optimizer sources agree; the unused comparison coordinate
argument yields byte-identical full-shape CPU StableHLO. First-step losses differ
by3.05e-5. This excludes the marker as an algebraic loss change, not GPU execution
or optimization instability. Add short same-state/same-batch GPU update replays
in ordinary and deterministic policies, serially after the live ceramic controls
and before long accuracy runs. Replace only the still-empty waiting accuracy
owner with a recorded successor, preserving every completed/live training stage.
Do not claim that execution noise explains the final error gap without evidence.
Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Measure near-wall accuracy independently of training allocation

Add geometry-only diagnostics on saved final64ceramic predictions: points within
one fixed training horizon of the reference's actual polygonal particle walls
and their complementary bulk. Use the same masks for every sampler; predictions
or evolved reference fields never define regions. Retain the requested global
channel-mean space-time Euclidean score, and report separate regional norms,
physical-volume/time-weighted counterparts and error-energy contributions.
Check that regional squared norms sum exactly to the global quantities. This
distinguishes a sampling allocation from extra BC enforcement or changed
evaluation measure. No new inference/solve is needed for the completed area arm;
future final evaluations append the same diagnostic after saving their original
headline summary. Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Publish the diagnostic checkpoint on user request

The user explicitly authorizes commit and push in this turn. Save the same-state
ceramic replay/provenance scripts, actual-geometry replacement check, regional64
metric helper/tests and evaluation hook, queued replay stages, and current task
records. These are research diagnostics; production defaults remain unchanged.
The master figure and website were already published. Do not repeat deployment
for this docs/tests-only checkpoint, nor interrupt/restart the live serial jobs.
Use dev commit, regular merge into main and push main only. Keep raw fields,
weights and external run logs outside Git. Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Stress actual channel rolling supports before long runs

The existing32geometry support audit covers saved endpoint banks. Add64fresh
online input draws spread over the planned20kseed42sequence, and every spatial
revision during each selected geometry's actual lifetime. Use the canonical
producer and pool builder for bulk512,wall512,and wall1024; preserve capacities
10240/10240/12288. Check complete derivative/BC supports and conditioning against
the original full graph, without any solve or label-based choice. Record finite
cohort limits and CPU overlap with the ongoing ceramic wall run. Do not enlarge
capacities or alter the queued training unless actual overflow requires it.
Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Compare sampling controls on the same complete residual rows

A small sampled training loss does not certify full-domain PDE convergence.
Use the first held-out native development geometry, all nonmouth graph rows and
16new stratified positive times plus0for IC diagnostics. Compare the completed
new area/CDF and historical successful area models on exactly these inputs;
add the wall final model after it finishes. Rebuild only its known visible graph,
reuse conditioning/mesh metadata without loading evolved reference fields, and
keep original AC/CH residuals unweighted by adaptive training coefficients.
Report near-particle/bulk residuals plus separately normalized mouth/IC errors.
This is a diagnostic spot check, not a new reference or final64accuracy metric.
Run on CPU with explicit limited affinity; disclose overlap with GPU training.
Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Keep wall allocation experimental after complete controls

All three new ceramic20kcontrols and19owner stages completed with matching cold
states, fixed inputs and geometry/time streams. Final64channel-mean errors are
area.324341,CDF.044964,wallCDF.326235; historical successful area.045541 prevents
interpreting the failed rerun as a large demonstrated CDF advantage. No default
promotion. The final wall model repeats the early area-shrinkage/AC defect found
in the failed area model, while mouth/IC errors remain small in the spot check.
A geometry-only initial-interface coverage check uses three declared phase bands,
all initial pools and first50actual draws: wall allocation modestly reduces raw
interface counts but retains weighted coverage and does not miss the interface.
Do not claim simple core omission explains the failure. Relation:
pino-unified-rolling-core-halo.

## 2026-11-12 — Qualify matched ordinary-mode runs with measured execution noise

Identical cold-state/batch GPU updates are not bitwise repeatable in ordinary
mode despite identical plain/marked StableHLO. With deterministic_ops=true all
12updates, including the extra unused coordinate input, agree exactly. This
establishes an execution-noise source, not that it causes the complete20kaccuracy
gap. The forced-gradient-refresh replay costs median.311s ordinary versus7.260s
deterministic; these are not normal per-step training averages. Preserve the
ordinary default and timing/accuracy caveats, rather than silently imposing a
costly global policy. Existing serial owner continues to the five-case resource
and geometry accuracy work. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Save completed diagnostics and the compact preparation bottleneck

The user explicitly authorizes commit and push. Publish only the three new CPU
diagnostic scripts and three memory files, preserving external arrays, weights
and logs. The master figure and website are already published. Completed real
1024-bank Spinodal probes show compact sampling saves memory but currently costs
more overall because CPU batch preparation dominates. The earlier warm16-bank
microbenchmark is insufficient to predict that cost; do not promote a sampler
or change a live paired experiment from this observation. Record the open CPU
cache/preparation investigation and keep the existing serial accuracy queue.
Use dev commit, regular merge to main and push main only. Do not rerun completed
expensive diagnostics or alter the current production defaults for publication.
Relation: pino-unified-rolling-core-halo.


## 2026-11-12 — Isolate exact host preparation optimizations from live controls

Actual1024-bank compact probes spend more time preparing batches than updating
on GPU. CPU profiling identifies segment-distance partition construction and
repeated complete two-hop union/remapping as candidates. Prototype an exact
spatial-index candidate filter with the original segment-distance predicate,
and dense node-ID maps replacing sorted search, in a separate research module.
Validate every core, measure, support and payload value against frozen production
before considering integration. Keep the current full/wall5k controls and their
source unchanged. These are implementation optimizations, not changed wall bands,
halos, random seeds or loss measures. Do not promote from a small warm-cache
microbenchmark; record cold geometry, fresh sets and cache-hit costs separately.
Relation: pino-unified-rolling-core-halo.


## 2026-11-12 — Diagnose conservative-potential accuracy before sampler promotion

The canonical full-coordinate conservative-potential5k pilot finishes at test
phase relative error.608780. Sparse support cannot explain this full-grid result.
Preserve the queued matched compact pilot and existing SOTA. Inspect one final
full-model trajectory against its native reference, including initial physical
RHS, potential residual and original CH residual on complete rows. Low potential
loss is not a full-trajectory accuracy guarantee; its output mapping also
amplifies some spatial errors. Use saved configuration/checkpoint and exact
known graph, with no label-driven change to sampling or new reference solve.
This is a diagnosis of the changed coordinate/loss, not evidence that ordinary
core+halo or near-wall sampling is intrinsically inaccurate.
Relation: pino-unified-rolling-core-halo.


## 2026-11-12 — Separate the experimental potential control from the accepted SOTA

The user questions the reported60.9%full-grid error because the accepted result
was below5%. Clarify explicitly: this is the new conservative-potential output
with identity metric after5k, not a rerun of the original direct-phase/stable
resolvent SOTA. The original same8case metric was18.205%at5k,13.010%at10k,
8.748%at20k,and4.833%at50k. The saved configurations differ only in formulation,
metric,budget and run name; historical hardware/execution still prevent a strict
same-card causal comparison. Budget alone does not account for the observed
new5k result. Keep original default/checkpoint, label both experimental arms
explicitly, and do not present new-full versus old50k as a sampling ablation.
A sparse implementation must preserve useful convergence as well as exact
supports. Further candidate work needs the old scheme as a clearly separated
baseline; no silent formulation promotion. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Test unbiased quadrature of the original residual norm

The original stable residual metric is dense and cannot be silently localized.
Before another neural experiment, derive and check a two-independent-sample
estimator of its quadratic norm. For p=v/sum(v), W=diag(p), original metric P
and conservative-coordinate r=T Rchi, Q=alpha P D and K=W^-1 Q^T W Q W^-1.
If independent sampled volume measures a,b each have expectation p, then
E[(a*r)^T K (b*r)]=||Q r||_W^2, including parameter gradients at a fixed model.
The two samples must share the same geometry/time and remain independent;
squaring a single estimated integral would introduce a variance bias. Since
Q1=0, subtracting a deterministic anchor residual preserves the full objective
and removes constant-gauge noise per draw, at the cost of its complete stencil.
Individual cross estimates can be negative or have excessive variance. Validate
identities, gradients, gauge handling and actual-graph Monte Carlo variability
before deciding whether a training trial is justified. Do not describe this as
a validated optimizer or an exact loss on each sampled batch. Keep production
and the live channel queue unchanged. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Add a pure sampling control that retains the original SOTA

The independent quadratic estimator is mathematically correct, but actual
local-group loss SD is4.6–8.5times its mean, with73–76%query support. Scattered
samples reduce SD to.32–.37timesmean but require the entire graph. Do not promote
this as a practical compact method from expectation identities alone.
Add a clearly named rolling residual-row control to the original direct-phase,
hard-mass, stable-metric trainer. Sample rows AFTER the unchanged dense metric;
keep complete field/derivative/global-constraint support. Preserve all original
geometry/time/model/optimizer draws. This is an accuracy-control experiment,
not a claimed compact decoder or a completed solution to the five-case goal.
Use bounded independent host row pools invalidated on geometry replacement.
No default changes or interruption of the live channel comparisons; any GPU
control must wait for the current serial owner. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Queue original-scheme controls with complete row provenance

Implement the opt-in rolling residual-row control and retain the original
direct-phase field, hard mass, dense stable metric, physical/time/geometry draws
and learning-rate schedule. It is a diagnostic of fewer loss rows, not compact
decoder support. The pool records actual row IDs plus only small point/volume
snapshots, allowing independent inverse-CDF replay without storing dense metrics
or future solution labels. Set reuse is finite quadrature; do not claim each
adaptive gradient is conditionally unbiased. Six CPU checks and a real96input/
491520row replay qualify integration, not trained accuracy.
Schedule60step resource and cold5k full/row512 pairs after live accuracy owner
646658 completes all channel controls. Require unchanged source bytes, same idle
GPU, sufficient disk and strict cold-state/input/reference/endpoint checks.
Reject overlapping GPU runs, automatic restarts or promotion from this preflight.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Measure locality before changing the Spinodal residual metric

Investigate the input-only filtered potential residual Q=alpha P D, where P is
the accepted stable metric and D is the original positive regional Laplacian.
No training code or queued source changes. For a diagnostic only, retain
off-diagonal Q entries inside predetermined symmetric physical-radius masks
and set each diagonal to minus its off-diagonal row sum. This preserves Q1=0
and volume self-adjointness but changes the norm; it is not an exact truncation
of the old objective. Check its nonconstant spectrum/rank, errors on growing
modes, frozen PINO residuals and complete two-hop field-query dependencies.
Use radii1/1.5/2/3/4/6/10times the unchanged operator horizon, with no reference
trajectory in construction or tuning. A short range with small matrix error
would only justify a controlled training candidate, not prove equal accuracy.
Reject a locality claim when useful approximation requires nearly global
support. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Compare localized loss norms independently of filter sign

A localized filtered residual can reverse sign without changing its squared
loss. Matrix Qlocal-Q error alone is therefore not an accuracy/optimization
criterion. On the full nonconstant input-graph eigenspace, inspect singular
values of Qlocal Uplus diag(1/qplus). Their squares give exact extremal ratios
of localized/original quadratic losses. The best global scalar squared is
2/(rmin+rmax), with worst relative norm distortion(rmax-rmin)/(rmax+rmin).
This input-only, sign-invariant diagnostic cannot establish training accuracy;
retain first-pass matrix errors and spectra rather than deleting inconvenient
results. No training formula/default or queued source changes.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Check a local exact initial-rate lift without changing queued trials

Across8known geometries, the tested symmetric hard-radius filter truncation
strongly distorts the original quadratic norm even after optimal scalar
rescaling; useful larger radii consume nearly/full query support. Do not deploy
that cutoff from smaller matrix storage alone. As a separate isolated candidate,
use the known initial PDE rate in the conservative coordinate: chi_dot0=-Mmu0/
alpha. Define a(t)=1-exp(-t/tau), b(t)=tau*a(t), g(t)=s(t)*a(t)/a(T), then
chi=b(t)*chi_dot0+g(t)*network(s(t)). Thus chi(0)=0, chi_t(0)=chi_dot0 and the
original physical initial rate is exact, independent of learned parameters.
The existing decoder coordinate s is unchanged. Choose tau from the explicit
known-input homogeneous stable-rate upper bound: lambda_bar=2max(row_sum(D)),
qbar=max(0,M*lambda_bar*(epsilon^2*lambda_bar+beta*(3mean(phi0)^2-1))),
tau=1/max(1/T,qbar). This is a lifting timescale, not a time-integrator stability
claim. It avoids an unbounded t*initial_rate term; no future field is prescribed.
Precompute mu0/rate only from the original initial graph. Neural dependencies
remain the same complete two-hop halo. Test IC, physical time JVP, mass and
full/compact loss/parameter gradients before any training or promotion. Keep
all queued production files and defaults unchanged; this prototype is only
under docs/tasks. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Clarify the graph spectral-bound notation

The preceding initial-rate entry used row_sum(D) as shorthand incorrectly: the
Laplacian matrix itself annihilates constants and has zero row sums. The actual
code and intended Gershgorin bound use lambda_bar=2max_i sum_j a_ij, where
Df_i=sum_j a_ij(f_i-f_j) and a_ij are the stored nonnegative neighbor coefficients.
No numerical formula or experiment changed; the active derivation is corrected
explicitly and the earlier decision retained. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Isolate the waiting original-scheme control before lift integration

The original-row owner is still waiting with zero child stages. Preserve its
133 frozen source files byte-for-byte and complete their Python import closure
with current example sources before any production edit. Verify imported module
origins and known-input geometry construction from that isolated directory.
Then explicitly supersede only this waiting owner and run its unchanged original
full/row scientific controls from the frozen source tree, preserving the old
journal and the same live accuracy predecessor. This deliberate revision allows
opt-in initial-rate development without silently changing a queued baseline.
Do not interrupt the active channel owner or its child; no GPU overlap/restarts.
Integrate the tested lift only behind explicit configuration with unchanged
physical parameters, architecture, time draws, objective and halo support.
Training accuracy remains unproved; retain all current SOTA defaults.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Integrate and queue the exact-rate candidate without promotion

The opt-in initial-rate lift now uses the canonical train.py, loader, evaluator
and rolling geometry/core-halo path. Compute prescribed rates on the same
rounded initial graph as the selected neural dtype, rather than mixing FP64
known rates with FP32 derivative coefficients. Record the derived timescales
from input-only data; encoder channels and complete two-hop support remain
unchanged. Default-off full/spatial presets retain the existing potential
control's physics, time draws, loss fraction, model and optimizer. Reject stored
rate fields in physical-bank files; derive them during loading and generation.
Ten focused CPU checks and24actual width256/geometry-replacement evaluations
qualify integration, not learned L2 accuracy. A finite frozen-source owner waits
behind original-row controls, then runs full/bulk/wall resource60 and cold5k
pilots with strict cold-state, all actual geometry/time stream, physical-input
lift and independently reduced final native8metric checks. Five thousand steps
is a same-budget convergence diagnosis, not acceptance against the50kSOTA.
Do not launch overlapping GPU work or promote from algebraic identities.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Integrate exact host indexing and quantify local-group variance

The prior64geometry audit established exact candidate filtering and node-index
remapping without changing cores, coefficients or complete halo support. Move
those CPU operations into the compact Spinodal path, preserving the same final
point-to-segment floating-point predicate and ordered core draws. Extend the
real-input comparison to the newly introduced prescribed-rate arrays and
rolling replacements. Compare against the already frozen pre-index source,
not a rewritten reference implementation. Leave all live/waiting queues on
their existing frozen snapshots; this integration does not rewrite timings.
Separately measure local potential-loss quadrature variability on saved actual
PINO residual fields. Distinguish fewer independent spatial groups from repeated
core slots, and quantify the complete-query cost of increasing coverage. Do not
use reference labels or a single frozen-residual diagnostic to claim trained
accuracy or to alter the PDE/preconditioner. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Measure wall density before calling an equal split densification

An actual Spinodal input has78.33%of its physical volume within the current
one-horizon wall band. Allocating half the core slots to that stratum therefore
reduces wall sampling density relative to volume-proportional sampling. Check
64previously selected training geometries and all8reserved known geometries,
using geometry only, at quarter/half/full-horizon bands. Compare complete-core
loss quadrature variance and two-hop support on the two saved PINO residual
fields; keep physical-volume weights, independent sampling randomness and the
existing operator horizon unchanged. A band width is a sampling choice, not a
new physical boundary or a truncated operator. Do not claim trained improvement
from this diagnostic or modify the live/frozen queues. The preceding annotation
turn was a clarification of existing evidence, not new compact-training progress;
this followup must produce multi-geometry evidence before selecting a new route.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Add a source-identical half-band control after the waiting lift trial

The72geometry audit finds the current full-horizon Spinodal wall band occupies
59.29--82.49%of volume; half-horizon occupies32.26--44.22%. Keep128slots/two64slot
groups/halfwall allocation and change only the sampling band to.055; the physical
horizon stays.11. All9216actual full/half-band sets retain complete two-hop
support within512inner/1024query capacities. Frozen loss variability is improved
for the inspected residuals, but trained improvement is not established. Add an
explicit opt-in preset and a finite60step-resource/cold5k/audit followup after
the existing initial-rate queue completes. Train from that predecessor's exact
frozen source with a CLI band override, so the existing full and wall controls
remain valid; do not mutate or supersede any running/waiting owner or snapshot.
Use the existing strict auditor on full/wall/halfband, including cold states,
actual geometry/time draws and independent final8geometry phase norms. Preserve
all original controls and promote nothing without trained evidence. Same-card
idle/memory/disk and actual predecessor process checks remain required.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Independently reduce final channel fields before comparing samplers

The existing serial owner checks cold states and actual input streams, but its
final pair summary reads the cohort evaluator's scalar aggregates. Add an
isolated CPU postprocessor that independently reduces saved prediction/target
arrays, verifies targets against the declared local-FEM files, and checks all
predeclared geometry IDs and unweighted field aggregates. Preserve the existing
phase/all-times versus flow/positive-times metric and report that distinction.
For actual multi-arm comparisons also require complete config/source parity
except declared spatial settings/runname, actual condition/time/geometry streams
and initial/final known-input arrays. Validate with controlled corrupted
artifacts and an already completed accepted run, without importing training or
re-evaluating a model. Do not alter live queue sources or claim the unfinished
20kcomparison has passed. Historical single-run validation is not same-card
performance evidence. Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Retain the resource-probe source-parity failure explicitly

The new independent pairing validator correctly rejects a strict five-arm
source-identity claim for the completed60step probes. The first full-coordinate
source predates two sampler edits: skipping wall-distance work for unsplit
groups and rejecting nonfinite total sampling mass. Full mode executes neither
changed sampler path, so this does not by itself invalidate its measured timing;
nevertheless its109file snapshot differs in two files. Preserve that failed
strict-source report and the actual diffs. Do not weaken the validator or relabel
it as passed. The four later compact probes share all109source files and pass
cold-state/configuration/actual-stream/initial-final-input/timing checks. The
current20kfull/bulk/wall study still needs its own final strict validation,
independent saved-field reduction and same-card resource comparison.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Measure channel residual concentration before adding sampling arms

The complete-support checks and geometry-area audit do not establish whether
wall allocation reduces actual PDE quadrature variance. Use the saved5000step
bulk model and three declared initial known geometries to evaluate full-domain
normalized PDE residuals on CPU, with the same time-JVP/physical lifting and
rounded derivative coefficients. Compare full integration to the existing
bulk512/wall512/wall1024 sampling rules; do not train an extra arm, use reference
fields or modify live sources. Compute exact first/second moments by inverse-CDF
interval probabilities and the law of total variance, retaining iid within-tile
sampling for shortened tiles. Also replay actual draws to check the formula.
Keep near-boundary volume rows distinct from the explicit BC quadrature, which
all arms retain. Conditional loss-estimator variance is not gradient variance,
trained L2 or proof of causality; CPU timings are not a GPU speed comparison.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Preserve host coordinate precision in the channel sampling audit

Initial channel SpatialPool construction consumes the saved build_bank FP64
coordinates; neural/operator execution rounds its payload to FP32. Online
replacement payloads are already FP32. The first frozen-residual diagnostic
rounded initial coordinates before classifying the wall band, moving threshold
nodes and changing area fractions. Keep its physical fields and original report;
recompute sampling statistics in a new receipt from the raw host coordinates.
No inference, training, production dtype or physics change is needed. Require
agreement with the independently recorded16initial-geometry area audit.
Source inspection also finds canonical audit_training_inputs replays geometry/
time identities and final operators, not recorded spatial_pool_ids/core_ids/
halo_counts. Retain that narrower scope; add an independent spatial replay
before claiming final compact-run validation. Do not retroactively describe
an input-stream pairing pass as proof of the core/halo draw sequence.
Relation:pino-unified-rolling-core-halo.


## 2026-11-12 — Replay every recorded channel core/halo selection independently

Add an isolated CPU auditor of actual spatial_pool_ids/core_ids/halo_counts.
Reconstruct geometry slot replacements from the recorded FIFO schedule, retain
raw initial coordinates and canonical rounded online replacements, and replay
revision-keyed candidate sets and per-step pool choices. Independently check
complete support from nonzero domain and BC stencil entries. Reject missing
steps, wrong shapes, stale geometry identities, altered cores or halo counts.
Validate on deliberate corrupted synthetic traces and all completed compact
60step resource arms before using the same tool on the20kruns. This adds evidence
without modifying live trainer/sampler sources, timing, RNG streams or defaults.
Full-run geometry validation and field-error evaluation remain separate checks.
Relation:pino-unified-rolling-core-halo.
## 2026-11-12 — Separate boundary-region field errors from sampling coverage

The completed support and frozen-residual audits do not establish where actual
solution error resides. Add an isolated CPU saved-field diagnostic for the
channel comparison, using the explicit sampling band0.075 and the training
grid's physical boundary polylines. Distinguish the complete boundary band
(including inlet/outlet, as in the sampler) from the upper/lower solid-wall
band. Evaluation queries are cell centers, not boundary vertices: reconstruct
the boundary from the declared geometry, never from the query cloud's envelope.
Retain the existing unweighted space-time phase metric and report regional
numerator/reference energies, RMS and normalized contributions that sum back
to the original global squared relative error. Undefined regional ratios remain
explicit. Require original reference/configuration/cohort identity before
reducing fields. Validate against analytic fields and historical accepted saved
predictions; historical regional scores do not prove current sampler benefits.
No field/reference-based training adaptation or live-source/default change.
Relation:pino-unified-rolling-core-halo.
## 2026-11-12 — Do not infer spatial GradNorm weights from regional solution errors

The user's regional-error annotation raises a possible wall/interior loss split.
Keep its interpretation explicit: reference-relative field error is an evaluation
quantity, not the trained PDE residual or parameter-gradient norm. The near-wall
band is a volume stratum, distinct from exact boundary-condition quadrature.
For normalized mean PDE losses the physical objective is f*L_near+(1-f)*L_inside,
with f the physical-volume fraction, not the evaluated point fraction. Adaptive
coefficients on these terms change the training metric; they are not merely an
unbiased sampling correction. Separate diagnostics are useful, but retain the
current objective and controlled queue until residual/gradient evidence supports
a separate balancing experiment. Low regional solution error alone does not
establish that its training term is underweighted. No GradNorm change is made.
Relation:pino-unified-rolling-core-halo.
## 2026-11-12 — User defers spatial loss splitting and gradient balancing

The user explicitly requests continuing the original experiment plan and
deferring the two-region PDE-loss/parameter-gradient balancing proposal. Keep
the current normalized residuals, physical-area weights, optimizers and serial
full/bulk/wall comparison unchanged. Do not launch a spatial GradNorm ablation
or a new gradient-balancing branch. The completed saved-field regional diagnostic
is evaluation only and may accompany the final comparison. This defers one
optimization idea, not the overall rolling core/halo unification goal or the
already queued Spinodal controls. Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Queue the existing independent channel checks after GPU experiments

The running comparison owner performs its original input and cohort checks but
does not invoke the newer complete spatial replay and independent field/regional
auditors. Schedule those already planned checks with a separate CPU-only owner,
after both the channel comparison and the existing final Spinodal queue complete.
Freeze the channel run's actual production sources and the existing audit helpers;
verify their bytes and runtime import locations. Use two explicit CPU cores and
retain commands, exit codes and outputs. Do not modify any running owner, training
source, loss, sampling schedule or default. Waiting for the final GPU queue avoids
introducing CPU contention into its timing comparison. A failed or missing owner
must produce a retained failure instead of silently restarting work. This adds
completion automation, not an experiment or the deferred gradient-balancing idea.
Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Retain completed bulk512 as a control, not a new default

The first channel cold20k compact arm completes its canonical input audit and
three predeclared local-FEM evaluations. Mean phase error is 3.295%, but pressure
is 8.884% on average and 13.589% in the worst case; its centered response to
geometry has relative error 1.208. Do not promote from phase accuracy or the
mean-principal-errors-below-10% flag alone. Continue the original wall512/full
controls and retain chemical-potential scores, worst cases and geometry response.
The new wall arm has identical cold model/optimizer bytes, 109 frozen sources
and nonspatial configuration; full sampled-stream pairing remains pending.

Reuse the existing independent saved-field reducer on the completed arm to
confirm its original FEM targets and reported norms before interpreting it.
Preserve a frozen driver/auditor receipt and keep its scope separate from the
queued complete spatial replay, cross-arm pairing and regional diagnostics.
This CPU-only reduction took 9.904 s on cores 206/207 during wall initialization/
compilation, before its first logged update. Record that overlap rather than
describe the wall cold-compilation timing as wholly isolated. The full completion
owner still waits until all GPU experiments finish. No loss change, new training
branch or deferred gradient-balancing work follows from these partial results.
Relation:pino-unified-rolling-core-halo.

## 2026-11-12 — Diagnose pressure offsets without correcting reported errors

Decompose the completed bulk512 pressure-error energy into the spatial mean
at each positive saved time and its spatially varying remainder. Check the
orthogonal identity and original FEM targets, and reproduce the raw reported
norms. Mean-offset contributions are 71.09%, 93.30% and 83.62% for the three
reserved cases, and 93.96% for their centered common-physical geometry response.
This identifies an error mode, not its cause or a corrected model accuracy.
The implemented symmetric-stress zero outlet traction fixes the pressure
reference in both PINO and FEM; a spatially constant pressure shift changes
that condition. Do not subtract reference-derived offsets, declare pressure
gauge freedom, or infer a missing boundary condition from this decomposition.
Preserve the original full/bulk/wall queue and all current losses. The user's
deferred spatial loss/gradient balancing remains deferred. Retain the standalone
CPU source and receipt; no inference, solve or new training is involved.
Relation:pino-unified-rolling-core-halo.

## 2026-11-13 — Distinguish a usable compact channel run from default replacement

The user asks about phase/velocity accuracy versus the old full model and permits
stopping the near-wall arm if it is clearly ineffective. Re-read the independent
historical full-field audit and completed bulk512 cohort report on the same three
reserved geometries. Full versus compact means are 1.6435%/3.2950% phase and
1.5172%/3.0375% velocity: roughly twice the error, or +1.6515/+1.5203 percentage
points. Compact training is a working alternative; retaining the full default
does not imply an implementation failure. This historical comparison is not a
same-hardware/execution causal isolation of sampling.

For the conditional stop, compare all five matched monitoring evaluations from
14k through 16k. Near-wall phase is worse at every point, but velocity is better
at every point. Checkpoint-average phase is 4.3729% versus bulk 4.0196%; velocity
is 2.9898% versus 3.1007%. These correlated checkpoints on one geometry describe
a tradeoff, not independent trials or proof of no benefit. Keep the existing
bounded 20k arm for now; do not stop on the stronger, unsupported claim that both
fields receive no benefit, and do not promote or add near-wall trials. Preserve
the user's conditional stopping authorization if later evidence establishes it.
No loss split, new balancing branch, source change, or process interruption.
Relation:pino-unified-rolling-core-halo.

## 2026-11-13 — User unconditionally stops all current and queued experiments

After clearing the thread goal, the user explicitly says “先都断掉吧”. This
supersedes the prior conditional stop and bounded-run continuation. Stop the
current channel trainer, its workers, all five queue owners and monitoring;
preserve all outputs and require explicit authorization before any resumption.
Do not keep running merely to reach 20k or complete the already queued audits.

Verified process groups were terminated by SIGTERM at05:43:45UTC. All nine PIDs
subsequently disappeared, GPU compute processes are empty, and observer2846
exited normally. Preserve original journals and process evidence under
/root/autodl-tmp/tf-logs/pino-user-stop-20261113-01. Set the five current journals
to stopped_by_user and the active wall stage to interrupted_by_user, without
fabricating successful completion or deleting artifacts. Last recorded wall
loss is16700; latest saved model is15000, with no final optimizer state. Full20k,
the waiting Spinodal training controls and final CPU audits did not run.

The research objective remains incomplete. Leave its task file unarchived and
mark the dashboard paused with an explicit no-auto-resume point. The goal tool
confirms no active goal after the user's clear action; do not recreate one.
No numerical-default or Git change. Relation:pino-unified-rolling-core-halo.

## 2026-11-13 — Resume only uniform channel training on the new GPU

The user now explicitly authorizes a fresh background uniform core/halo channel
run on RTX PRO 6000, with resource tuning and a phase-error target below2%.
Verify the new GPU and benchmark resources rather than reuse prior-card timing.
Keep the successful physical model, network and normalized loss unchanged;
first vary core count and time blocking, then select an explicit long budget/LR.
This authorization does not restart the old interrupted owners or promote defaults.

The user corrects the second investigation from ceramic corrosion to Spinodal.
That part is explanation/source inspection only: identify the altered output and
residual metric, and explain sampling-only alternatives. Do not launch training
for either Spinodal or ceramic. Preserve the earlier failed/partial evidence.
Relation:channel-uniform-pro6000-and-spinodal-audit.


## 2026-11-13 — Bound new channel resource selection and separate Spinodal changes

Use four60-update same-card profiles with B8/Nt36/timeblock18 and unchanged
physics/network/loss. Select the largest uniform core>=1024 below94%active memory
whose30k warm estimate is no slower than full20k; otherwise select a faster
eligible core for20k. If neither qualifies, stop for explicit review. This finite
policy targets the user's accuracy/time tradeoff without claiming equal-error
speed from short probes. Set the explicit LR tail to5e-6, retain1k checkpoints,
500-update development evaluations and final reserved3 evaluation. Rejected:
unbounded tuning, changing physical loss simultaneously, or using old-card timing.

The initial support check failed on a misnamed encoder field before any GPU
training. Preserve that failure, correct only the check, and start a new named
owner after32geometry complete-support validation passes. No automatic numerical
fallback or truncated halo is introduced.

Spinodal source inspection confirms exact global mass projection and dense
stable-resolvent loss prevent simply discarding all non-halo neural queries.
The prior potential/identity pilot removed both dependencies but changed the
optimization problem. A sampling-only final-residual-row control can retain the
successful scheme, at the cost of global queries; it exists but has no training
result. Keep that distinction explicit and do not launch Spinodal in this task.
Relation:channel-uniform-pro6000-and-spinodal-audit.

## 2026-11-13 — User retains full-field Spinodal

After the explanation, the user explicitly chooses to retain the original
full-field Spinodal route. Keep direct phase output, global mass projection
and the dense stable-resolvent metric as the accepted scheme. Do not proceed
with compact-potential, residual-row or other Spinodal training controls.
Their retained code and failed/partial evidence remain research history; no
deletion, default change or Git action follows. This settles the Spinodal part
of the current task and does not stop the newly authorized channel workflow.
Relation:channel-uniform-pro6000-and-spinodal-audit.

## 2026-11-13 — Plan a FEM weak-residual neural-operator control

The user asks whether FEM natural Neumann treatment can be used in PINO and
requests an experiment plan. Inspect the actual ceramic-corrosion P1 assembler,
BDF reference and paired-derivative losses, and consult FEINNs, Finite Operator
Learning and the FEniCSx mixed-boundary derivation. Propose a third arm using
the same network/physical fields with mass-lumped weak FEM residuals. Standard
nodal test functions are precomputed; no learned test network or spatial AD is
required. Preserve original KKS map, soft IC/mouth losses, L1 PDE reduction,
scales and optimizer, rather than alter representation and metric together.

Keep Neumann test rows and signed FEM stiffness contributions; drop only mouth
test rows while retaining their trial columns. Homogeneous natural conditions
do not guarantee an unconverged continuous NN has zero pointwise normal
derivatives. Regional nonlocal closure has the analogous finite-horizon caveat.
This case already uses a mesh for node/volume generation, so do not claim a
mesh-free preprocessing advantage here. Allow FEM to be competitive; the
purpose is attribution, not selecting a weak baseline.

Detailed staged plan:docs/tasks/fem-weak-pino-comparison-plan.md. No new code,
training, reference solve, plot, default or Git change. Existing channel owner
continues; Spinodal stays full-field. Keep exactly the existing active task.
Relation:channel-uniform-pro6000-and-spinodal-audit.

## 2026-11-13 — Defer FEM comparison until the user's channel confirmation

The user asks to record the FEM weak-residual comparison as TODO and execute
only after they confirm the two-phase-flow experiment is finished. Mark the
plan deferred and add a dashboard TODO with this explicit release condition.
Do not implement, prepare, train or automatically chain the comparison after
channel completion. A process exit is not the user's confirmation. Existing
channel work remains authorized; no process, numerical-default or Git change.
Relation:channel-uniform-pro6000-and-spinodal-audit.

## 2026-11-13 — Finish channel probes only; release ceramic FEM comparison

The user explicitly reverses the FEM deferral: finish the current channel
resource tests, record them without starting its selected long training, then
start ceramic FEM weak-residual training comparisons. Stop only the scheduler
while its final child finishes; terminate the stopped scheduler after confirmed
child exit0 and reconstruct all four resource summaries. The completed journal
records long_training_cancelled_by_user; no channel20k/30k training exists.
Reject automatic continuation under the superseded earlier authorization.

Implement mass-lumped P1 nodal weak rows with all signed stiffness contributions
and complete incident-element support. Retain physical coefficients, KKS field
map, timeJVP, soft initial/mouth conditions, original five losses and Adam20k.
Do not add a learned test function, coordinate preconditioner, changed output
representation or separate homogeneous-Neumann loss to FEM. LocalAD retains
its two explicit Neumann terms. This isolates the discrete operator/boundary
route, not a simultaneous optimization redesign.

Use the original known-input bank and actual core draws, preserve cold model
and optimizer bytes, rolling geometry/time/core sequences and final64refined
local references. Allow only method-specific halo/connectivity capacities.
Keep signed FEM coefficients rather than silently filtering them as nonlocal
positive exchanges; the real64geometry preflight contains477negative values.
Run fixed2k feasibility then three sequential cold20k arms on the same current
PRO6000, with1k model checkpoints and no concurrent GPU contention. Fine local
references are existing validated data, never training labels. Preserve failures
and stop on unexplained audit errors. No default promotion or Git action.
Relation:fem-weak-pino-comparison-plan; channel-uniform-pro6000-and-spinodal-audit.


## 2026-11-13 — Recover only the ceramic comparison's postprocessing failure

The FEM20k training and online-input audit finished successfully. All64saved
predictions and headline norms exist; the subsequent independent regional
reduction stopped at a1.1068e-14 absolute discrepancy because its relative
threshold was2e-13. CPU replay reproduces every headline value bitwise;
extended-precision accumulation confirms maximum headline/extended relative
drift3.224e-14 and differently ordered/extended drift2.197e-13. This is floating
point reduction order, not a training or physical discrepancy.

Use explicit1e-11relative tolerance for independent float64 positive norm sums,
retaining the strict coordinate/time/field checks and separate physical metric.
Do not alter headline norms, weights, PDEs, trained parameters or reference.
Retain the failed owner journal and all outputs; run only missing CPU regional
postprocessing, then launch a new explicitly linked continuation for nonlocal
and localAD. No FEM retraining or repeat GPU inference is needed. Current user
asks status; completing the already authorized three-arm comparison persists.
Relation:fem-weak-pino-comparison-plan.


## 2026-11-13 — Audit the nonlocal reproduction before assigning a method effect

The user points out that the historical nonlocal recipe converged well and
suspects an accidental change. The current same-seed nonlocal arm remains near
30%development error, versus the historical successful few-percent result.
Compare actual saved sources/inputs, not just matching seeds. Loss, operator,
network, optimizer, normalization and parameter-gradient code are byte-identical;
cold model/optimizer, initial known-input bank and all planned draws match.
First10000actual core traces match exactly;270installed-event journals through
13500updates match after excluding worker/cache timing. Five early/late actual
rolling payloads rebuilt by isolated old/current constructors match bitwise.
Current and historical configs produce byte-identical959374-character lowered
update graphs. The new selectors/checkpoint cadence do not alter this graph.

First-update CH losses differ by4.292e-6 despite identical cold inputs; older
hardware was RTX4090 and current hardware is PRO6000. The old launcher also
explicitly disables compilation caching and reserves90% rather than80%memory.
Current inherited XLA_FLAGS is unset, with no deterministic/TF32 override.
This supports investigating execution/reproducibility, not a proven cause or
permission to claim general nonlocal inferiority. Preserve all failed evidence.

Keep the existing matched comparison running unchanged. Queue exactly one
additional cold20k replay from the historical source directory, original
preset/seed/launcher flags, on the current GPU after the existing queue completes.
It will compare all actual inputs/cold bytes and verify final64heldout disjointness.
It reproduces recorded source/settings, not an unavailable historical software
installation or GPU. No defaults, model/PDE/optimizer edits, Git action, or
restart of stopped channel/Spinodal work. Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Keep the recovered old-source result separate from causal attribution

The matched three-arm20k comparison and final64audits are complete. FEM weak
channel mean6.0736%, current nonlocal32.8062%, localAD32.4065%. The separately
queued historical-source nonlocal replay on the SAME PRO6000 has recovered:
four-case weighted phase3.0655%at19k, versus32.8551%for current-source19k.
Final original-input audit and64evaluation remain pending at this observation.

Reject a claim that this GPU itself necessarily prevents convergence. Also
reject attributing recovery to a specific source edit, cache flag or allocator
setting: the replay changes source/launcher details together and prior symbolic
and actual-input audits found matching mathematics. Preserve the failed run;
complete the already queued audit/evaluation before reporting a final64ranking.
No automatic default promotion, code rollback or additional training sweep.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Confirm frozen-source recovery with the common64cohort

The bounded frozen historical-source control completed20k, independent online
reconstruction, exact original cold-state/full-sampling/bank comparison,64heldout
disjointness and final saved-field/regional audit. Current PRO6000 primary64
means: phi3.8175%,c4.6205%,channel mean4.2190%; training1605.92s. The historical
same-seed channel mean was4.5541%. Thus convergence is reproducible using the
historical source/preset/launcher combination on the current GPU.

Preserve the distinct failed current-source/launcher run32.8062%; do not replace
it in the matched comparison or claim the experiment isolated a source bug.
Source/launcher/autotuning/repeatability attribution remains unresolved despite
matching mathematical graphs and actual inputs. No automatic rollback, default
promotion, extra sweep or Git operation. Remaining diagnostics stay in the active
task rather than declaring the full investigation solved.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Visualize all ceramic comparison arms with separate metric definitions

The user requests error distributions and convergence. Plot all64final20k
sample/channel-mean Euclidean space-time errors, with all four current-GPU arms
including the failed first nonlocal run and the recovered historical-source
replay separately labeled. Use logarithmic-error KDE, Scott bandwidth and
three-bandwidth tails, equal maximum violin width and inner quartiles.

Use only actual21recorded four-case development evaluations for convergence:
physical-volume/trapezoidal-time weighted phase/concentration norms, mean and
sampleSD per channel, no smoothing. Reject interpreting these as64test curves
or silently merging the two metric definitions. Preserve single-seed and
source-plus-launcher qualifications. No additional inference or training.

Follow Helvetica/NPG6–7pt editable PDF+PNG style; preserve figures externally
with a CPU renderer and repository direct-path manifest. No automatic README,
website/default promotion or Git action. Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Simplify the ceramic comparison to three explicit PINO labels

At the user's explicit request, omit the failed first-run trace/distribution
from the presentation and remove replay wording from displayed labels. Use
Nonlocal PINO, Local AD PINO and FEM PINO in that order. Identify the separate
reference as FEM numerical reference, not a fourth trained method or a zero
error line. Preserve every retained numerical value, both evaluation measures,
source/launcher qualification and the original failed-run evidence in provenance.

Keep the four-arm figures/manifest/renderer externally and write revised figures
under the three-methods subdirectory. Update the compact direct-path record,
not numerical defaults or README/site publication. No inference, training or
Git operation. Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Publish the approved ceramic distribution and reproducible comparison

The user explicitly authorizes README/website publication, recording current
results, commit and push. Curate only the approved three-method PNG/PDF pair
(94,162bytes), with direct source/configuration provenance and build-time size
validation. Add mean/sampleSD, hardware/timing and reference distinctions to
both public descriptions; preserve the original four-arm evidence in task records.

Include the opt-in FEM implementation and related verification/reproduction
support needed to make the published comparison usable. Leave unrelated
Spinodal/channel implementation changes local. Numerical defaults remain
unchanged. Use dev -> regular main merge -> push main; validate the staged-only
tree and retain byte copies of unrelated work before branch operations.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Verify the ceramic distribution publication without changing defaults

The user-approved three-method distribution and reproducible results are now
published: content b00510f, regular main merge132b789, successful Pages run
43416337906. Nine live pages and both curated figure files match the validated
build byte-for-byte. Record the exact deployment and tests in the publication
receipt; preserve all58unrelated or partially staged files and existing defaults.

Reject using publication as automatic promotion or proof of a universal method
ranking: the single initialization and source/launcher qualification remain.
The requested README/site/Git deliverable is complete, while causal numerical
diagnostics stay open with no new training queued.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Isolate reproduction and correct the actual ceramic default route

The user requests a diagnosed cause and a validated best nonlocal default.
Separate the definite stale train_default import from the failed explicit-preset
reproduction; the former does not explain the latter. Compare identical saved
cold inputs under current/frozen source and controlled launcher settings before
attributing convergence to source edits. Require a current-entrypoint cold20k
validation and final64evaluation before promotion. Preserve single-run limits;
do not freeze a favorable seed into the strategy or tune against test labels.
No Git action or restart of stopped sampling tasks is authorized.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Test measured GPU update nondeterminism before reverting source

Identical first-update calls within one executable differ; the actual nonlocal
gather transpose also shows nonidentical atomic scatter accumulation against
a consistent CPU oracle. Thus reverting source is not a demonstrated fix.
Run a bounded deterministic/source control, measure throughput, then require
full cold validation. Do not call the entire final error gap explained solely
by scatter until that intervention is validated. Repair the separately stale
default import and save execution provenance; preserve physical/PDE defaults
and historical presets during diagnosis. Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Bound a fixed-linear adjoint control instead of global slow determinism

Global deterministic execution removes all measured repeated-update differences,
but costs about1.38s per update versus0.06s ordinary execution on this PRO6000.
Test an opt-in fixed dense adjoint for sampled core/halo linear operations,
keeping every forward edge difference and all physics/losses unchanged.
For G_i=sum_j a_ij(v_core_i-v_neighbor_ij), the exact field pullback is D^Tz;
core extraction has pullback C^Tz, including duplicate sampled core IDs.
Construct only the selected batch matrices, not the entire rolling pool.

Known geometry/operator coefficients remain prescribed; this path is not for
learning geometry gradients or forward AD through the operator. Historical
presets retain their existing path. Require independent transpose/field-gradient
checks, GPU repeatability and timing, then cold20k/64cohort validation before
promoting the optional adjoint or changing execution defaults.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Accept the repaired ceramic default after canonical cold20k validation

The actual train.py CLI without --config completed cold20k, independent online
reconstruction, full paired cold-state/input equality and final64local-FEM
evaluation. Current-source/config parity passes for93Python files. Primary
phase3.696453%,concentration4.483867%,channel mean4.090160%,sampleSD0.548288
percentage points recover the historical-source4.219004% level; the earlier
unsuccessful control remains32.806225%. Promote six-particle width256 physical
rolling nonlocal with exact fixed field adjoints and explicit autotune0.

Keep unchanged PDEs, original forward pair differences, physical outputs,
five losses, Adam schedule and sampling. Retain old explicit presets. This
changes execution and fixes stale default routing; it is not evidence of an
incorrect historical PDE formula. The stale route is separate from the failure
of an explicitly selected preset. Do not attribute the whole error gap to one
atomic operation or one autotuning decision; those effects were not isolated
at full training budget.

Accept the measured cost:42.718min process wall,102.36ms warm median update,
20.316GiB active peak, versus26.77min recovered original run. Reject global
determinism because its probe costs~1.35s/update. Preserve single-initialization
and same-environment limits, runtime-only seed selection and field-only custom
VJP scope. Existing published figures retain their checkpoints/timings. No Git
action or automatic additional experiment is authorized.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Publish the validated ceramic SOTA default and current results

The user now authorizes SOTA confirmation, README/website updates, commit and
push. Publish the validated six-particle width256 fixed-adjoint nonlocal default,
its execution provenance and focused regressions. Update the overview and case
chapter with64case channel mean4.0902%, phase3.6965%,concentration4.4839%, and
42.72min current-GPU training cost. The four-case weighted overview becomes
phase2.9046%/terminal5.4357%; label its norm/cohort separately.

Retain original field/comparison figures and their provenance; do not relabel
old predictions or timings as the current checkpoint. Reject bundling unfinished
Spinodal/channel code. Validate the exact staged source/site, preserve all
unrelated work, then use dev -> regular merge main -> push main and verify Pages.
No new training, reference solves or dependency changes are needed.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Verify the ceramic SOTA default publication

Publish only the validated25file repair/documentation scope: content95bce5b,
regular main merge4c2ef61, Pages43436212919 build/deploy success. Nine live HTML
pages and both retained comparison image files match the tested build. Preserve
all57unrelated files and partial DEVELOPMENT edits; no experiments are restarted.
Record exact release checks and live verification in
`artifacts/ceramic_sota_publication_validation.json`. The user-requested default,
README, website, commit and push deliverable is complete. Optional FEM diagnostics
remain deferred; the main field/comparison figures keep their original data.
Relation:fem-weak-pino-comparison-plan.

## 2026-11-13 — Extend the FEM PINO comparison to3Dmelting without assuming a ranking

Use matched cold10k nonlocal and natural-Neumann P1Kuhn-tetrahedral/lumped-mass
PINO, keeping the original conditional network, hardIC, latent residual,
optimizer and complete rolling core/halo sampling. Both controls declare
no autotuning. Check element algebra independently before GPU resource probes.
Evaluate the existing8native references and one independently solved localCG2
case separately; preserve the local reference's user-accepted precision limits.
Reject using native reference alone to demonstrate a nonlocal accuracy advantage,
coarsening FEM on purpose, or assuming3D itself makes FE algebra worse.
No default promotion, additional64FEM solves, stopped-task restart or Git action.
Relation:fem-weak-pino-comparison-plan.


## 2026-11-14 — Retain both reference metrics in the completed melting FEM pilot

Paired cold 10k runs pass initial-state, complete input and current-source audits.
With complete-support sampling on both sides, warm inclusive times are 14.10 ms
nonlocal and 14.22 ms FEM; there is no demonstrated substantial speed advantage.
Native eight-case phase means are 0.1790% / 0.0745%, whereas independent local
CG2 case 005 gives 0.1156% / 0.1934%. Preserve both results, the single paired
initialization and the local reference's user-accepted refinement limits.

Reject the assumption that FEM PINO must query the full mesh or be worse merely
because the problem is three-dimensional. This P1 Kuhn mesh has six surviving
stiffness neighbors, allowing the same core/halo sampling. Record the validated
optional implementation and results without promoting defaults, hiding the
opposite reference ranking, starting additional runs or performing Git actions.
Relation: fem-weak-pino-comparison-plan.


## 2026-11-14 — Compare full-coordinate channel PINO with a genuine mixed FE weak loss

Extend the existing task at the user's request. Keep the accepted nonlocal
full20k accuracy baseline and remeasure its current-card update cost because
the physical GPU UUID changed. Build quadratic isoparametric triangles whose
nodes are the same spatial queries, P2 phase/mu/velocity and P1 pressure, using
the independent solver's coupled weak terms and natural boundaries. Retain
network, JVP, hard constraints, geometry prior, SOAP and cold20k budget.

Use positive consistent mass diagonals for the squared weak-row metric; P2
row-sum lumping is not positive. Reject a naïve Laplacian-only substitution,
omitting CH outlet flux, an unstated P1/P1 saddle-point comparison, or comparing
historical wall time as if the physical GPU were unchanged. The different weak
metric and boundary enforcement are explicit parts of the method comparison.
No default promotion, paused sampling restart or Git action.
Relation: fem-weak-pino-comparison-plan.


## 2026-11-14 — Complete the channel FEM comparison without promoting its defaults

Final20k means on the same three local-FEM reference geometries are nonlocal/FEM
phase1.6435/4.6465%, velocity1.5172/4.3892%, pressure5.2840/7.1489%,
chemical13.9541/43.7908%. Current-card probe updates cost1.5993/1.4169s:
this nonlocal recipe is more accurate, while the FE update is faster. Preserve
both findings, paired cold states/all20kdraws,114source checks and independent
norm audits. Reject treating historical different-GPU whole-run time as strict
same-device timing or promoting the less accurate FE default.

Different residual norms/natural BCs and approximate FE-interpolant divergence
remain confounders; do not claim a universal discretization ranking from one
initialization and three reused geometries. Optional diagnostics require a new
request. Archive the completed task, keep its old URL as a forwarding page and
retain all external artifacts. No new training, website publication or Git action.
Relation: docs/tasks/archive/fem-weak-pino-comparison-plan.md.


## 2026-11-14 — Publish channel comparison with observed three-case distributions

Use four field-wise convergence panels from actual development monitoring and
four paired-dot final distribution panels for the three reserved geometries.
Do not manufacture 64 samples, smooth convergence, or fit a violin KDE to three
observations. Mean bars summarize the displayed values; log axes show raw error
ratios without percentage scaling. Keep nonlocal NPG C0 and FEM PINO C2, and
name the numerical FEM reference distinctly in captions.

Publish selected PDF/PNG exports, direct provenance, necessary reproducibility
sources and case README/report updates under current authorization. Preserve
all unrelated pending code and use dev -> main regular merge -> push main only.
No new training, default promotion or reference solve.
Relation: channel-fem-publication.


## 2026-11-14 — Verify channel comparison publication

Publish the36file scoped comparison as daa9c86 / regular main merge81ec0c4.
Pages43547238968 builds/deploys successfully; nine live HTML pages and four
selected PDF/PNG files match the validated build byte-for-byte. Nineteen staged
numerical regressions and figure/data/font/layout checks pass. Preserve all67
unrelated files and partial DEVELOPMENT edits. Archive the completed publication
task and record verification in a documentation-only follow-up commit; website
content and defaults remain unchanged. No new experiment is started.
Relation: docs/tasks/archive/channel-fem-publication.md.

## 2026-11-14 — Requested violins and genuine cohort convergence

At the user's explicit request, replace the final three-case paired-dot display
with log-error KDE violins, with quartiles and a clear N=3 limitation. This
supersedes the previous choice against a three-observation violin; no cases are
added, omitted or fabricated. Reevaluate the actual saved 0/5k/10k/15k/20k
weights on the same three reserved FEM references to obtain arithmetic means
and sample standard deviations (ddof=1). Reject deriving a cohort SD from the
single-geometry every-500-step monitor or inventing intermediate checkpoints.
No retraining, physical/default changes or Git publication is part of this turn.
Relation: channel-fem-statistical-figures.

## 2026-11-14 — Restore development convergence with requested local smoothing

Keep the accepted final violins unchanged. Restore41actual single-development
geometry records, all solid lines, with raw thin traces under local-linear
LOWESS trends in log10error. At the user's request show approximate pointwise
95%trend confidence intervals from circular-block residual bootstrap, explicitly
conditional on smooth trend/short-memory residual assumptions. Reject labeling
this single trajectory as multi-seed or test-cohort confidence, treating all
steps as iid replicates, or replacing actual logs with five-checkpoint data.
Record all smoothing parameters and bootstrap draws; no training/default/Git
changes. The previous cohort mean/SD experiment remains retained externally.
Relation: channel-fem-local-smoothing.

## 2026-11-14 — Publish approved statistical figures and adopt their styles

At the user's request, publish the current solid raw/LOWESS convergence with
conditional pointwise95%bootstrap trend bands and the approved final violins.
Adopt these visual templates for future figures in PLOTTING_GUIDELINES; retain
original measured data, appropriate sample/seed definitions and qualified
interval assumptions. Do not infer repeated-run confidence from one trajectory
or mechanically copy the channel's span/block parameters to unrelated data.
Keep NPG method colors, Helvetica, editable PDF plus PNG and automatic log
limits. Scope Git publication to figures, reproducibility and README/site/rules;
preserve unrelated numerical work. User authorizes dev->main merge/push/Pages.
Relation: channel-statistics-publication.

## 2026-11-14 — Verify publication of approved statistical plot templates

Content0d831f1merged/pushed as mainf2b9127; Pages43556036346build/deploy succeeded.
Nine live HTML pages and four selected PDF/PNG assets match the candidate build
byte-for-byte. The accepted images and template policy are public; retain the
conditional trend-CI and three-case violin qualifications. Preserve67unrelated
pending files and partial DEVELOPMENT edits. Archive the task and publish its
verification receipt in a documentation-only follow-up, leaving the verified
website unchanged. No new training or default promotion.
Relation: docs/tasks/archive/channel-statistics-publication.md.

## 2026-11-14 — Verify the reported stale website violin before changing assets

Six ordinary/cache-bypassing live HTML/PNG/PDF responses match the accepted
release; fresh Chromium displays the correct violin. Retain current source
and assets. Cache-Control:max-age=600 makes a stale client copy plausible,
but the user's cache was not inspected. Provide a fresh direct image URL and
force-refresh instructions instead of claiming an unobserved deployment defect
or performing an unnecessary redeployment. No Git operation or numerical work.
Relation: docs/tasks/archive/channel-violin-web-check.md.

## 2026-11-14 — Add a full local spatial-AD channel PINO control

The user's requested local-AD addition concerns the current random-wall coupled
NS--CH operator. Historical prescribed-flow CH PINN diffusion comparisons cannot
be inserted into these plots. Add explicit local spatial gradients/Laplacians,
including third derivatives implied by streamfunction velocity, while retaining
the same hard lifting, time JVP, SOAP, cold20k, actual geometry/time draws and
nine original strong-residual/BC losses. Use the same qualified local FEM
references. Validate derivatives/parameter gradients and full update resources
before a long run; chunking must preserve the effective loss and samples.
Reject an unlabeled hybrid, changed BC family, or presumed method ranking.
No numerical default promotion or Git operation is authorized.
Relation: channel-local-ad-comparison.

## 2026-11-14 — Permit efficient sampled local AD with independent boundary losses

User explicitly points out that local AD needs no full query mesh or halo and
requests separate boundary losses. Stop the resource-only full-AD owner and its
waiting cold20k queue; do not use their incomplete timing as a method comparison.
Test1024/2048 fresh uniform interior queries, without replacement, while keeping
the full geometry encoder and all original wall/outlet quadrature points. If
M interior nodes carry normalized physical weights m_i/W, use sampled PDE
weights M*m_i/W and average over K draws. The expectation equals the existing
full discrete spatial objective; do not renormalize the sampled weights. Keep
all five explicit BC losses, with physical AD normals/traction, and existing
Dirichlet hard lifting. The current channel nonlocal control also has these
explicit BC terms; do not claim they are absent or silently remove them.
Report method-specific query counts/time blocks, common references and measured
time to error, rather than requiring equal point counts. Same time/geometry RNG
streams are preserved with a separate deterministic PDE-query namespace.
Relation: channel-local-ad-comparison; supersedes full-query-only control scope.

## 2026-11-14 — Predeclare sampled AD production after finite resource checks

The finite sampled owner37019 tests1024queries/block18 and2048queries/block9,
alongside a new same-card nonlocal full-grid probe. On paired/resource success,
run2048queries/block9 cold20k, retaining B8/Nt36 and all192boundary points. This
accuracy-oriented query budget is chosen before held-out evaluation;1024 is a
resource probe, not a competing completed accuracy result. Preserve actual
query IDs and automatically audit all draws and the same three FEM references.
Full-query owners15899/34407 and their worker groups are stopped; one recorded
full update peaked79.67GiB and cannot establish warm throughput. Tests cover
the unbiased estimator and independent unchanged BC terms. No Git/default change.
Relation: channel-local-ad-comparison.

## 2026-11-14 — Plot ceramic components while channel AD continues in background

User explicitly requests ceramic three-method component violins and smoothed
convergence. Switch foreground memory to this CPU-only task; leave the existing
channel sampled-AD queue running. Preserve the three previously published20k
checkpoints and all64final-test samples. Do not silently replace the published
nonlocal arm with the later canonical-default run. Show phi and concentration
separately, and distinguish21four-case weighted development records from64-case
unweighted space-time final distributions. Use approved publication typography,
NPG method colors and solid raw/trend lines. No retraining or Git operation.
Relation: ceramic-component-comparison-figures.

## 2026-11-14 — Resample complete ceramic geometry trajectories for trend intervals

Use the accepted channel figure layout, solid raw traces, log-error local-linear
LOWESS and final log-KDE violins. Ceramic has four development geometries and
21 measured records; enumerate all 4^4 = 256 bootstrap selections of complete
geometry trajectories, smoothing each arithmetic geometry mean with span 0.30.
This preserves within-geometry temporal dependence. Reject resampling individual
steps as independent observations or copying the channel single-geometry
residual-bootstrap assumptions into this different cohort. Describe the bands
as approximate pointwise small-cohort intervals conditional on one training
trajectory, not cross-seed uncertainty or guaranteed population coverage.
Keep the weighted four-case monitor separate from the unweighted 64-case final
space-time norms. Direct saved-field audits and exact bootstrap moments plus an
independent analytic convolution check validate plotted reductions. Sync local
README/site PNG/PDF assets; no training/default/Git changes.
Relation: ceramic-component-comparison-figures.

## 2026-11-14 — Recover sampled channel AD after CUDA graph allocation failure

The first sampled queue stopped before any cold20k training: the1024/block18
60-step probe passed, but2048/block9 failed while instantiating a4713-node CUDA
command buffer, with two graphs alive. The log explicitly reports driver OOM;
this is not a measured PDE divergence. A97%preallocated JAX pool leaves little
external driver headroom even when live arrays use much less. Retry the finite
queue with an explicit80%allocator for both AD probes and production, retaining
97%for the full-grid nonlocal probe. Record each child environment. Keep all
physics, SOAP,2048production queries,192BCpoints,B8/Nt36/block9 and ordinary
compilation unchanged. Do not silently disable command buffers or reduce the
training batch. Preserve the failed journal; a new queue must pass all resource
and pairing gates before automatically starting cold20k. Prior1024results remain
short-probe evidence only, not a completed accuracy comparison. No Git action.
Relation: channel-local-ad-comparison.

## 2026-11-14 — Expand derivative comparisons to a complete example suite

User makes all-example three-method comparisons and README/site statistical
figures the persistent objective. Create one umbrella task and retain channel
AD as its live child; this is an explicit scope expansion, not a silent task
switch. Audit existing final runs before rerunning, and do not substitute old
PINNs, different physics, numerical FEM solves, or short resource probes for
missing PINO controls. The five main PINOs are certainly in scope; clarify
whether pilot/legacy examples are additionally requested. Preserve SOTA defaults,
negative evidence and source-frozen live jobs. Serialize GPU/FEniCS execution;
continue independent CPU preparation. No Git operation is authorized.
Relation: pino-three-method-suite; channel-local-ad-comparison.

## 2026-11-14 — Confirm five PINOs and add a matched Electropolish weak operator

User explicitly selects the five main PINO examples, excluding pilot/legacy
examples from this goal. Start the missing Electropolish FEM arm with the existing
101x51 rectangular nodes, two conforming P1 triangles per cell, exact element
gradients and row-sum masses. Integration by parts gives K_ij=int gradNi.gradNj;
lumped time/reaction terms yield D=M_lump^-1 K. Zero side flux is natural;
top/bottom columns remain in complete free rows, with original soft Dirichlet
losses. Keep five original L1 groups, weights, network, Adam10k, original rough
initial profiles and actual rolling core/time/condition streams. Native graph
references remain monitoring only; final comparisons use the shared local-FD64
cohort. Reuse generic row indexing without using nonlocal kernel coefficients.
No defaults or local-AD boundary family change. Independently verify element
assembly, energy, zero flux, refinement, complete sampled rows and network
parameter gradients before training. GPU experiments wait for the live channel.
Relation: pino-three-method-suite.

## 2026-11-14 — Use common local monitoring and serial fresh Electropolish controls

Existing Electro41-record monitors use native graphs, while final64errors use
localFD. Add read-only four-case localFD monitoring at every250updates for all
three methods; keep its physical inputs/reference fields out of loss APIs.
Use the declared FP64uniform21-time grid for reference selection, checking the
cached FP32neural time coordinates separately to avoid rounded search indices.
Run fresh three-way cold10k controls for common convergence and current-card
resource data, preserving historical results. Finite owner104855 waits for
channel owner81883 to finish successfully and checks process identity; no GPU
contention or FEniCS solve. Same initialization, actual condition/time/core draws,
BCfamily and nonlocal/default recipe remain explicit. Audit before publishing.
Relation: pino-three-method-suite; artifacts/pino_three_method_suite.json.

## 2026-11-14 — Preserve the Melting hard initial lift in a genuine operator-AD control

Add an opt-in local-AD random-ellipsoid operator arm, preserving the encoder,
spatial-only cross-attention/time FiLM, cold Adam10k, actual condition/time/core
streams and the latent tanh PDE metric. Do not reuse the old single-IVP AD PINN.
The prescribed Euclidean SDF is currently evaluated by bisection: differentiating
its branch trace is not implicit differentiation of the closest-point equation.
Compute its known spatial gradient/Laplacian from the unique closest surface,
independently validate against sphere formulas and finite differences of the
existing float64 distance solver, and take AD jets only of the learned correction.
For outward distance d=-s, outward normal n, and surface shape operator S,
grad(s)=-n and Hess(s)=-S(I+dS)^-1 away from the medial axis. Singular projection
or nonfinite jets must be reported, not silently regularized. This is analytic
known-input geometry plus local AD network differentiation, stated explicitly.
Apply the unchanged u=u0+t*f lift and r=u_t-N1*(lap(u)-2*tanh(u)*|grad(u)|^2)
-N2*tanh(u)+N3. Add explicit physical Neumann mean-square loss on six faces;
do not constrain latent normal derivatives, which have a different weighting.
Use independent boundary RNG so original interior/time/condition streams stay
paired. Existing defaults and independent reference acceptance remain unchanged.
Relation: pino-three-method-suite.

## 2026-11-14 — Preserve full-field Spinodal structure in the local-AD arm

Use the accepted full-field hardIC/physical-volume mass projection and eliminated
chemical potential. The local PDE is T*(phi_t-M*lap(mu)), with
lap(mu)=beta*((3phi^2-1)*lap(phi)+6phi*|grad(phi)|^2)-epsilon^2*bilap(phi).
Differentiate the learned correction through fourth order; retain analytic
known Fourier-IC derivatives. Hold the quadrature mean constant in spatial
coordinates while retaining its time/parameter dependence. Reuse the original
input-only stable resolvent as an explicitly nonlocal loss metric, not as the
local PDE derivative. Add separately normalized physical n.grad(phi) and
n.grad(mu) MSE on the existing boundary measure, on positive sampled times;
keep the original20%initial-PDE fraction. Initial ambient data need not satisfy
wall flux at t0. Rematerialized query chunks and exact condition-gradient
accumulation reduce memory without dropping any physical point/resolvent
column or adding optimizer steps. Qualify derivative, objective/gradient and
resource behavior before full50k training. Defaults remain unchanged.
Relation: pino-three-method-suite.

## 2026-11-14 — Use explicit nodal P1 weak CH for Spinodal FEM PINO

Assemble signed P1 stiffness and positive lumped nodal mass on each existing
Gmsh triangular mesh. Keep both original boundary and centroid-domain encoder
streams unchanged; evaluate the FEM PDE on mesh vertices. The same hardIC and
mass-projection formula uses the FEM nodal mass in this arm, an explicit
quadrature difference rather than an alleged identical pointwise residual.
Eliminate mu=beta*(phi^3-phi)+epsilon^2*M_lump^-1*K*phi and apply the weak phase
operator again, with natural homogeneous Neumann conditions for both fields.
Build the same stable-part resolvent construction from the FEM self-adjoint
operator; retain every signed stiffness coupling, no kernel or clipping.
At the common centroid evaluation points, query the continuous neural phase
with its nodal-mass shift and interpolate the eliminated nodal mu with P1 basis.
Record this reconstruction and quadrature difference. Original default and
native reference remain unchanged. Independently verify element energies,
constant/mass identities, weak residuals and parameter gradients before training.
Relation: pino-three-method-suite.

## 2026-11-14 — Qualify a common local Spinodal cohort before method ranking

The existing eight reserved10mode/T3 geometries have only native nonlocal
references, so native errors alone can confound discretization and neural
optimization. Prepare matching independent mixed-P2 FEM trajectories at the
same centroid queries and five times, using the existing declared h=.035/.025,
dt=.0025/.00125 checks. Run this serially after GPU queues finish, not concurrently
with JAX GPU. Each geometry must pass physical matching, phase space/time
refinement and mass/energy checks; retain chemical refinement at positive times
and state the solver's analytic initial-mu reporting convention. Keep native
comparisons too. Existing SOTA remains native-qualified, not retrospectively
promoted to continuum accuracy. The extra local data is read-only monitoring,
never an encoder/training payload. No method is selected by which reference
favors it. All three new cold controls use explicit ordinary/autotune0 execution.
Relation: pino-three-method-suite.

## 2026-11-14 — Match Spinodal comparisons on positive-time PDE collocation

The analytic fixed initial field violates the new geometry's homogeneous wall
conditions. Under the hard mass lift, the centroid-weighted mean phi_t(0) is
identically zero, whereas the strong local Laplacian of its initial chemical
potential has nonzero mean. On the eight reserved inputs the absolute mean
T*(phi_t-M*lap(mu)) is0.0148--0.1533, independently computed from Fourier jets.
The original resolvent preserves constants, giving a strictly positive initial
strong-residual lower bound. This constant mode itself has zero parameter
gradient under the hard mass projection; it is not alone proof of bad training.
More fundamentally, initial strong PDE/wall compatibility is not required of
the weak evolution for t>0. For the NEW matched nonlocal/AD/FEM comparison only,
set initial_residual_fraction=0 in all three arms and train at the same16positive
stratified times. Preserve exact hardIC and the original random-time stream,
including its unused leading zero. Keep the accepted SOTA default fraction0.2.
This supersedes the earlier comparison decision to retain20%initialPDE; it is
an explicitly shared loss-measure change, not a physical initial-data change.
No method is trained yet. Do not silently compare this new NL run with the old
SOTA as though their objectives were identical. Retain analytic initial-mu
reporting and a separate positive-time chemical error diagnostic.
Relation: pino-three-method-suite; /tmp/spinodal-initial-ad-compatibility.json.

## 2026-11-14 — Share figure mechanics without merging incompatible statistics

Use a common rendering layer for the five three-method comparisons, with explicit
case-specific loaders that recheck final saved physical-field norms. Keep each
case's declared channels, reference, cohort and time scope; in particular retain
channel's established positive-time algebraic-field convention and qualify
Melting's native8distribution separately from its accepted local single case.
Do not turn a native comparison into a claimed independent-local result.
All curves use actual records, thin solid traces and log-LOWESS. Where per-case
histories exist, bootstrap complete geometry trajectories (exact enumeration
for2/4cases; fixed-seed sampling for8), preserving time dependence and reusing
paired sample indices across methods. Channel's one-case history retains the
approved conditional circular-block residual-bootstrap trend interval. These
are different uncertainty scopes and must be stated in each caption, not
combined as cross-seed confidence. Reject incomplete final arms and do not
publish provisional curves as finished comparisons. Validate mechanics against
the already completed ceramic arrays; keep current published figures unchanged
until complete new data is available.
Relation: pino-three-method-suite; PLOTTING_GUIDELINES.

## 2026-11-14 — Render previews only after each complete comparison audit

Attach one finite CPU-only rendering queue to the four existing experiment
owners, using their explicit PID/start identity and successful final reports.
Snapshot the qualified renderer/statistics sources and reject changes before
rendering. Generate external preview pairs and full provenance automatically;
keep manual visual/metric review before README/site asset promotion. Do not
restart trainers, replace missing methods, or mark partial figures as final.
This advances the requested five-case figures while long comparisons run,
without extra GPU work or changing their scientific inputs. A failed dependency
or renderer stops later preview stages and retains the log.
Relation: pino-three-method-suite; docs/tasks/pino_comparison_figure_queue.py.


## 2026-11-14 — Keep the live dashboard short without discarding history

Reduce PROGRESS from1049lines to100lines covering the five-case objective,
actual comparison coverage, live dependencies, current errors and next action.
Retain the complete prior dashboard in
`tasks/archive/project-progress-through-20261114.md`; rebase its relative links
and verify inverse rebasing reproduces
all original text exactly. The prior dashboard mixed many completed and stopped
runs with current work, contrary to the short-dashboard role and making stale
process statements easy to misread. Rejected alternatives: deleting historical
qualification or continuing to duplicate every old task in the live dashboard.
No source, numerical choice, process, default or selected figure changes. This
is repository-memory maintenance during a verified live training wait.
Relation: pino-three-method-suite; artifacts/pino_progress_dashboard_compaction.json.


## 2026-11-14 — Reduce assistant monitoring to fifteen-minute intervals

User explicitly requests slower polling for the long training jobs. Check their
actual process/log state every15minutes and report only new evaluation records,
completed stages or actual failures; answer direct user requests promptly.
Reject minute-by-minute polling and repeated unchanged status messages. Keep
existing trainer/queue heartbeat behavior untouched so live source snapshots and
failure handling remain stable. This changes observation cadence only, not the
five-case objective, training budgets, queue order or numerical configuration.
Relation: pino-three-method-suite; inventory.monitoring_policy.


## 2026-11-14 — Monitor the complete test cohort in future three-way runs

User requests full-test-set evaluation throughout training for runs that have
not started, while leaving already running experiments unchanged. New Electro
controls evaluate all64local-FD cases every250updates; new Melting controls use
all8existing native test ellipsoids every250updates. Spinodal already evaluates
all8planned independent-local test geometries every500updates. Interpret
"for example64" as full existing cohorts, with their actual sizes explicit;
no additional reference cohort is silently invented. The live channelAD20k and
all completed ceramic/channel controls retain their original monitoring scope.
Evaluation stays read-only, outside loss/optimizer/sampling and never selects a
best checkpoint; final fixed-budget models remain the reported models.

Terminate and preserve only the four waiting, childless downstream queue owners
before editing their audit/plotting sources, then launch replacement serial
queues after validation. Keep the channel owner/trainer untouched. Update
cohort metadata, final audit completeness checks, whole-trajectory bootstrap
wording and reproduction documentation together. Rejected alternatives: keep
using small monitor subsets, silently label them full test statistics, or
alter a running comparison's monitoring midway. Future wall timings include
the larger evaluation cost and must be measured anew.
Relation: pino-three-method-suite; pino_full_test_monitoring_transition.json.

## 2026-11-14 — Add two matched temporal-fusion controls to the five-case study

User expands the goal to2–3fast PINOs comparing current spatial cross-attention
with subsequent layerwise time FiLM against joint(x,t)queries without FiLM.
Choose Electropolish and Melting and reuse their pending nonlocal10k arms as
baselines. Add two cold10k joint-query runs after resource qualification, keeping
physical losses, output constraints, online/core draws and complete-test
monitoring unchanged. Compare common initial backbone arrays, not incompatible
whole time-module/optimizer trees; report capacity differences. The separated
spatial and temporal affine maps are exactly one affine map on concatenated
Fourier features. Both retain one condition encoder call; the joint method has
Nt times as many attention queries, so timing must include actual differentiated
training and full-cohort inference. Old5k/Nt4Electro evidence is historical only.

Extend the existing wrapper with an encoded-query interface for3Dreuse rather
than modify live shared conditional/channel code. Schedule short controls after
Melting and before the longer Spinodal stage, replacing only verified childless
waiting owners as necessary. No changes to SOTA defaults, running channel,
derivative-control budgets or approved figures. Reject concurrent GPU trainers,
shortened controls presented as matched10k, or choosing a winning checkpoint.
Relation: pino-three-method-suite; pino-time-fusion-comparison.

## 2026-11-14 — Use64test inputs for both new time-fusion cases

User further requires nonlocal derivatives, a larger common test cohort,
convergence plots and final error distributions in the established style.
Electro already has64local-FD inputs. Extend Melting's native bank from8to64test
ellipsoids, retaining the existing10monitor/test inputs byte-for-byte and adding
56independently drawn inputs with a declared extension seed. Preserve local
CG2case005identity. Each additional reference must pass the existing full-cube
dt/dt2 time-refinement and physical-range checks; use the unchanged independent
CPU RK4 solver, with bounded parallel workers, before dependent GPU work.
Do not claim local-continuum qualification of the expanded native cohort.
All future Melting controls use this same64case monitoring cohort so the new
nonlocal derivative-control run can also be the time-FiLM baseline. No physical
or training draw is changed by enlarging read-only evaluation. Earlier8case
plans/results remain historical. Replace only verified childless waiting
Melting/Spinodal/preview owners; running channel and waiting Electro stay intact.
Relation: pino-time-fusion-comparison; pino_time_fusion_queue_transition.json.


## 2026-11-14 — Qualify complete-test temporal controls and restore serial owners

The matched nonlocal temporal controls reuse existing spatial-FiLM backbones;
actual initialization checks retain shared numeric leaves exactly. Report
stored-entry differences (Electro320706/264738, Melting85825/71665) instead of
claiming equal parameter capacity. Independent2D/3Daffine/JVP/gradient checks
pass. Extend the existing renderer with an explicit two-arm schema, retaining
three-arm behavior and full64cohort gates. The PDF edit probe accepts the actual
time-fusion labels; synthetic layout data remain qualification-only.

Replace only the previously stopped, childless waiting Melting/Spinodal/preview
owners. Serial order is channel -> Electro -> Melting64reference/three-way ->
two temporal controls -> Spinodal; direct receipts record each PID/start time.
Original channel and Electro owners stay untouched. Reject concurrent training,
shortened controls or treating the small reference smoke test as full-resolution
qualification. Complete64tests are inferred sequentially to bound GPU memory.
Relation: pino-time-fusion-comparison; pino_time_fusion_validation.json;
pino_time_fusion_queue_transition.json. No default/selected-result/Git change.


## 2026-11-14 — Record completed channel AD without changing selected defaults

The sampled localADcold20k and independent reserved-three audit now pass. Retain
all three final fixed-budget methods, separate phase/velocity/pressure/chemical
metrics and distinguish the single development history from the final3case
distribution. Do not claim AD dominates FEM on pressure or that one seed/three
reused cases establishes a universal ranking. Keep accepted nonlocal defaults.
Electro nonlocal10k also completed with full64monitoring; its result is an arm,
not a completed three-way comparison. Reject promoting incomplete AD/FEM data
or calling the new local drafts deployed. Channel preview visual review found
a clipped convergence legend, so defer asset promotion until its margin is fixed.
Relation: pino-three-method-suite; channel-local-ad-comparison.


## 2026-11-14 — Publish audited channel three-method figures locally

Promote only the final audited20k channel methods, preserving the single-case
convergence and three-case final metric scope. Move the clipped convergence
legend inward, verify all raw/statistical arrays unchanged, and retain compact
PDF/PNG assets with direct provenance. Extend the local website build to accept
completed case manifests with explicit cohorts and byte budgets, keeping old
assets and the prior FEM-section anchor. Replace only the verified idle preview
owner before its frozen renderer changes; leave every numerical source/trainer
untouched. Reject copying whole external histories or replacing accepted SOTA
defaults. The new four-case three-method collection has a separate4MiB cap and
1MiBper-file cap; current channel assets total510,654bytes. Nine-page build and
342local links pass; no browser GUI, Git or deployment is claimed.
Relation: pino-three-method-suite; archived channel-local-ad-comparison;
artifacts/channel_three_method_publication_validation.json.

## 2026-11-14 — Preserve failed Electro pairing and isolate prescribed inputs

All three Electro10k runs and individual64case evaluations finished, but the
strict pairing audit failed. Actual encoder images differ by up to1.788e-7
(AD/NL) and8.941e-7(FEM/NL); FEM initial values differ by1.192e-6. All actual
witness values agree with an independent FP64 NumPy SDF within4.2e-6, and frozen
numerical sources are unchanged. This supports roundoff as the explanation,
but does not make the original bitwise-pairing gate pass. Preserve the failed
journal, weights and diagnostic instead of loosening its tolerance after seeing
results. All dependent owners exited without starting their next experiments.

For a fresh controlled repeat, compute shared prescribed encoder/IC/Dirichlet
values outside the method-dependent GPU sampling compilation, using the existing
NumPy FP64 windowed SDF and one final FP32 cast. Keep the original FP32-rounded
curve vertices, profile coefficients, acceptance rule, queries and physics.
Add an explicit opt-in selector only to the three-way presets (and their temporal
control descendant); retain existing SOTA/default sampling. Measure its added
host preparation cost separately and in end-to-end time. Strict paired witnesses
must now match exactly, including initial values, before publication. First
qualify actual shared-query identity, independent physical values, unchanged
random draws and all three GPU preparation shapes; then run fresh three10k
arms and restore the full serial queue with explicit new identities. Rejected:
relabel the failed run passed, silently increase tolerances, or change the
rough-interface family/physical model to force agreement.
Relation: pino-three-method-suite; artifacts/electro_input_roundoff_diagnostic.json.


## 2026-11-14 — Resume strict Electro controls after independent input qualification

The common prescribed-input correction passes exact equality on64actual update
IDs×8profiles×3GPUquery layouts, retaining original coefficient/acceptance draws.
Twelve focused tests pass. Treat measured25–27ms as total sampler preparation,
not isolated incremental host overhead. Preserve attempt02 and its failed
pairing; its three individual final64results remain explicitly provisional.
Restore fresh cold10k Electro03, then unchanged Melting04,temporal02,Spinodal04
and preview06 serial owners after verifying old owners stopped andGPUempty.
Record exact process identities and dependencies; do not modify numerical source
while these runs are active. No production-default,physical-model,selected-asset
orGit change. Reject relaxing the audit or labeling completed inference as a
passed paired experiment. Relation: pino-three-method-suite;
artifacts/electro_shared_input_qualification.json;
artifacts/pino_shared_inputs_queue_transition.json.


## 2026-11-14 — Publish the qualified Electro three-method control locally

Fresh corrected10k Nonlocal/LocalAD/FEM arms pass the strict audit: identical
cold model/Adam state, complete coefficient/acceptance/time/core draws and exact
saved common-input witnesses; all41monitoring records contain64local-FD cases.
Independent saved-field norms and final inference agree. Publish final weights
only, with separate physical channels and unchanged full-space-time equal-node
norms. FEM has slightly lower error than Nonlocal in this one run; AD is higher.
Do not select another result to favor Nonlocal or infer cross-seed rankings.

Keep total cold wall, first compilation/update, warm differentiated update,
input preparation and active peak memory separate: sampled AD is faster per warm
update and uses less active memory, while its longer compile increases cold wall.
All methods retain the explicit common host-preparation cost and same device.
Correct the extension text's inaccurate "five L1 loss groups": code uses two
L1 PDE groups and three MSE IC/Dirichlet groups, with the sixth Neumann group only
for AD. This is a documentation correction, not a loss change. Preserve SOTA
field images/defaults and historical comparisons. Add reviewed PDF/PNG pairs,
exact provenance and consistent example/site captions; noGit/deployment.
Relation:pino-three-method-suite;electro-threeway-20261114-03/comparison.json.

## 2026-11-14 — Keep temporal-control publication separate from derivative comparisons

Reuse the reviewed-asset publisher for the two completed temporal controls, with
an explicit two-arm schema, complete64case/41record gates and a separate2MiB
collection. Retain pairing, differing temporal capacities, measured timing and
the separate Melting local-reference diagnostic in the compact provenance.
The website copies only selected, audited PDF/PNG pairs; an empty temporal
manifest means no result has yet been promoted. Reject treating queued controls
or synthetic layout checks as scientific results. Preserve numerical/renderer
sources frozen by the live queues, and keep all SOTA defaults unchanged.
Relation:pino-time-fusion-comparison; local publication only, noGit/deployment.

## 2026-11-14 — Publish Melting's qualified three-method results with two reference scopes

All three cold10k arms pass initial-model/Adam, complete sampling, source-byte,
explicit AD-boundary replay and saved-field audits. Publish the64native-reference
convergence/distribution, evaluated on24³queries at five times, alongside the
separate previously accepted localCG2case005 diagnostic. AD has the lowest
native-cohort error; FEM PINO has the lowest pooled error on the one local case.
Neither ranking establishes a universal winner. Preserve the local reference's
unpassed strict-refinement flag and the user's practical acceptance; do not
call it a qualified64case local study. Record measured cold-process costs,
warm inclusive medians and active peaks on the actual same GPU. Keep production
defaults and earlier selected images untouched. Reject mixing the one local
sample into the64case violin or hiding reference-dependent method ordering.
Relation:pino-three-method-suite;melting-threeway-20261114-04/comparison.json.

## 2026-11-14 — Publish the completed Electropolish temporal control

Both nonlocal cold10k arms pass complete64local-FD monitoring/final-field norms,
identical shared-backbone initialization and all actual input draws. Compare
final fixed-budget weights: decoder FiLM phase1.9713%,concentration2.3563%; joint
query2.0577%,2.4520%. Treat this as close accuracy in one initialization, not a
cross-seed significance claim. Record joint-query higher measured cold/warm
training cost and active peak, alongside its smaller stored-entry count;
parameter count alone does not predict query-dependent training memory.
Preserve the difference in temporal-module capacity and optimizer-tree shapes.
Promote only the reviewed real two-panel figures and their direct provenance;
retain older5kcontrols and current SOTA defaults. Melting's joint run continues
serially before Spinodal. No Git or deployment is authorized.
Relation:pino-time-fusion-comparison;pino-time-fusion-20261114-02/electropolish-comparison.json.

## 2026-11-14 — Retain the accuracy/cost tradeoff in Melting temporal fusion

Both nonlocal10k temporal arms pass full64native histories,128saved-field norms,
shared initial-backbone and complete actual sampling/source audits. Joint queries
reduce final native phase error from0.2860%to0.0935% and the separate accepted
localCG2case005error from0.1928%to0.1302%. Cold cost rises6.89to14.99minutes,
warm-inclusive median15.81to60.44ms and active peak1.45to9.36GiB. Publish both
outcomes instead of claiming the cheaper FiLM architecture always wins accuracy.
Keep late-step variability, one initialization, unequal time-module capacities
and native/local reference scopes explicit. Do not select another checkpoint or
change SOTA defaults from this comparison. Complete and archive the temporal
child after both local publications verify; the parent five-case goal remains
active for Spinodal. No Git/deployment.
Relation:pino-time-fusion-comparison;pino-time-fusion-20261114-02/melting-comparison.json.

## 2026-11-14 — Diagnose Spinodal's native/local reference gap before ranking training

The first two independent mixed-P2 references pass their refinement/invariant
gates but differ from the retained regional graph trajectories by21.54/31.20%
in volume-weighted phase norm. Add a read-only CPU diagnosis on these completed
files: verify prescribed inputs, compare equal-node and physical-volume norms,
separate positive-time chemical errors, and check the actual finite-horizon
kernel on the known Fourier modes away from walls. Distinguish a whole-space
symbol calculation from the bounded nonlinear evolution; neither alone
attributes the entire trajectory gap. Preserve the live reference queue and
all frozen training settings. Reject changing the horizon after seeing results
or reporting native fitting error as local-PDE accuracy.
Relation:pino-three-method-suite; Spinodal independent-reference qualification.

## 2026-11-14 — Refine a failed Spinodal reference without relaxing its gate

The sixth geometry1029fails the original spatial phase gate:1.3449% atT3 for
h=.035/.025, while time-step, chemical, mass and energy checks pass. Both old
queue owners and the reference child are terminal; GPU is empty. Preserve the
failedv1bank/journals and five qualified cases. Build a newv2bank, rechecking
and copying those qualified arrays unchanged. For1029reuse its existingh=.025
fine solution as the next coarse solution; explicitly addh=.018 with both
dt=.0025/.00125. Apply the same bounded refinement option to remaining cases
only if their original spatial gate fails. Keep all1%phase/5%chemical/invariant
thresholds and PDE/IC/geometry settings unchanged. Record every attempt and
its direct source, and independently recheck all saved gates before GPU probes.
Only the comparison presets' reference path changes; SOTA defaults remain.
Reject accepting the1.34%failure, skipping a reserved geometry, overwritingv1,
or rerunning the five already qualified reference trajectories.
Relation:pino-three-method-suite; spinodal-threeway-20261114-04 failure.


## 2026-11-15 — Qualify a CPU-only Taylor-AD candidate while the original probe continues

The full-width local-AD probe remains live after more than100minutes without a
completed first update; active CPU work is verified, but OS policy denies an
external stack capture. Preserve that process and every frozen source. In a
separate task-only module, test whether Taylor-mode AD can reproduce the same
first/second/fourth spatial derivatives with a smaller transformed calculation.
Use the installed JAX jet implementation with explicit unscaled Taylor terms
and exact integer factorial conversion. In2D, for unnormalized diagonals
d+=(1,1),d-=(1,-1), the algebraic identity is
Delta^2 f=(2/3)(D_x^4+D_y^4)f+(1/6)(D_+^4+D_-^4)f.
Independently check polynomial/Fourier fields and all parameter-gradient leaves
of a small actual two-stream network against existing nestedJVP. These are CPU
qualification diagnostics, not GPU timings or a qualified full-CH replacement.
Reject changing the live PDE/output/budget, restarting for an expired observation,
or promoting the candidate from a toy test alone. No newGPU/FEniCS work or
production dependency is introduced. Relation:pino-three-method-suite.


## 2026-11-15 — Respect Spinodal's measured LocalAD execution ceiling

The original full-field30step LocalAD probe completes normally, preserving
finite FP32 model/optimizer state. Firstupdate7001.67s; final20 inclusive median
8.20778s projects113.997h for50kupdates, above the predeclared24hceiling.
This is a measured execution-cost issue, not a terminal compiler hang, an OOM,
or a converged accuracy ranking. Let the already-running FEMprobe and existing
commonaudit finish; retain the queue's automatic budget stop. Before fresh long
controls, qualify an equivalent AD implementation with the same PDE/output,
architecture/physics/budget and paired inputs. Keep the isolated Taylor candidate
pending production-backward and GPUresource evidence. Reject silently launching
five days of updates, shrinking the50k budget, altering physics, or treating
30steperrors as final comparison results. Relation:pino-three-method-suite;
artifacts/spinodal_local_ad_resource_probe.json. No frozen source/default change.

## 2026-11-15 — Test Taylor AD on the full GPU workload before integration

All three original30step probes and strict common-state/input/source/reference
checks pass; only the originalAD projected114hcost fails the declared24hgate.
Both original queue/preview owners terminate as designed. The isolated actual
width256 FP32 fullCH/all121loss-gradientleaves check now passes(maxabs2.38e-7),
with CPU firstcalls740.02/94.04s and warm260.27/106.05ms(nested/Taylor), using
reduced diagnostic points. Do not extrapolate those times to fullGPUtraining.
Add a task-only30update GPU resource runner with the exact saved coldconfig,
model/SOAP initialization, full1536padded queries,B16,Nt16, physicalwalls and
rolling/time draws. Keep existing training/reference sources unchanged and
compare actual recorded inputs to the originalprobe. This is an execution
candidate, not a newPDE/output/sampling strategy or a converged result. Reject
integrating solely from theCPU microcheck or silently lowering50k. No additional
FEMsolve or secondGPUjob. Relation:pino-three-method-suite.


## 2026-11-15 — Correct the isolated probe's encoder-witness scope

TaylorGPUprobe01 stops before anyupdate because its new metadata exporter uses
only8testIDs while the originaltrainer exports16training monitors plus8tests.
Its freshmodel/SOAPbytes match exactly, and all8exported arrays equal the
corresponding original slices. Reuse the existing evaluation_indices helper
for the full24witnessIDs; keep all exactarray checks and failed01evidence.
No derivative/loss/precision/sampling change or relaxed tolerance. After verifying
oldprocess terminal andGPUidle, start new02probe with identical workload.
Existing CPUfullgradient proofs remain valid. Relation:pino-three-method-suite;
artifacts/spinodal_taylor_witness_correction.json.

## 2026-11-15 — Increase only Taylor-AD execution chunk after the completed probe

Full production30update TaylorAD probe02 completes with all exact initial
model/SOAP/input draws and finite FP32 checks retained. Independent median is
3.981214s/update (55.2946h projected50k), versus original8.207780s; peak active
20.438GiB. It improves execution but still exceeds the24h budget, with no final
accuracy claim. Both process and GPU are idle. Test querychunk512 after128,
keeping full1536queries, B16/Nt16, architecture, PDE, BCs, sampling, optimizer
and budget unchanged. Expose a required diagnostic CLI chunk argument, validate
it before GPU work, and record the sole computational-blocking config change.
Keep compiler flags unchanged to isolate this factor. Reject silently reducing
point count, changing the objective, or launching55h before qualification.
Relation:pino-three-method-suite;artifacts/spinodal_taylor_gpu_resource_128.json.

## 2026-11-15 — User omits Spinodal Local AD after measured resource cost

User explicitly requests skipping this AD experiment if it is indeed slow.
Omit Spinodal AD from the remaining goal; preserve its original and Taylor
30step resource evidence without presenting them as converged controls. Cancel
the proposed512query-block experiment before launch and remove its unused CLI
change. No AD process remains. Continue only the original matched Nonlocal and
FEM PINO cold50k controls and their qualified8case local-reference monitoring.
Keep the other four completed three-method comparisons and both temporal studies.
High cost is specific to the eliminated-chemical-potential fourth-order AD
formulation and implementation, not evidence that every local AD formulation
would cost as much. No new mixed-output reformulation is requested.
This supersedes the immediately preceding chunk-expansion plan. Preserve all
reference/numerical source snapshots; add separate two-method orchestration
and audits instead of altering frozen three-method reference helpers.
Relation:pino-three-method-suite; user instruction2026-11-15.

## 2026-11-15 — Make the Spinodal two-method presentation explicit

Use a distinct spinodal_nonlocal_fem comparison kind and nonlocal_fem figure
suffix for the user-authorized AD omission. Keep Nonlocal/FEM colors C0/C2
consistent with completed three-method figures. Require both final50k runs,
all101actual histories and all8common local-reference samples; missing AD is
allowed only with the explicit two-method audit/omission declaration. Preserve
strict three-method requirements for other cases. Add these four selected files
to the existing4MiB derivative collection after actual final audit and visual
review; do not rename them as three-method results or publish probe curves.
No training/reference source or current selected asset changes.
Relation:pino-three-method-suite; user omission2026-11-15.

## 2026-11-15 — Compare Spinodal references using identical error reductions

Read-only old SOTA final50k fields give4.9174% against the native reference and
32.2170% against independent local FEM when both use equal-node space-time
phase norms over identical8cases. The old published volume-weighted native
value4.8329% is independently recovered. Matched20500step old/new native
weighted errors8.6213/8.6880% show similar fitting progress, while the new final
run remains incomplete. Report this without claiming exact replay: initial-PDE
fraction changes0.2to0 and hardware/runtime differ; hardIC remains. Final new
comparison should include both references under the same equal-node metric,
retaining original volume-weighted numbers as supplementary historical evidence.
Reject interpreting the native/local percentages as comparable under different
quadratures, attributing the existing gap to a newly broken trainer, or treating
native fitting accuracy as demonstrated local-PDE accuracy. No horizon/PDE/source
change follows from this diagnostic. Relation:pino-three-method-suite;
artifacts/spinodal_sota_repeat_comparison.json.

## 2026-11-15 — Define reported training cost by the complete cold process

User explicitly requires all time from cold launch through training completion.
Use external parent stage elapsed time measured before Popen through child.wait
completion, including imports, initialization/input preparation, compilation,
all updates/rolling waits, in-training monitoring, model/log writes and teardown.
Warm-update timings and trainer-internal timers remain separately labeled
auxiliary measurements; never multiply warm time by steps and call it total.
Reference-bank construction, qualification probes, and separately launched final
reference evaluations/audits are outside the training process and listed as
separate scopes. Existing offline input banks remain pre-existing inputs.

Parent journals recover exact selected Ceramic times1608.454/1707.964/1260.563s
for Nonlocal/AD/FEM; prior published1605.919/1704.985/1258.223s were internal
trainer measurements. Channel AD/FEM parent times36560.920/28914.028s replace
shorter internal counters. Historical channel Nonlocal has only launch-adjacent
UTC/exit-observed timestamps,33044.111s: explicitly approximate, ten-second
polling plus monitor work, timestamp just after Popen, and a different physical
GPU. Do not claim strict same-device or sub-second full-process equivalence.
Electropolish/Melting and temporal controls already retain parent stage timers.
Update text/provenance without changing any training source, result or figure.
Relation:pino-three-method-suite; user timing clarification2026-11-15.

## 2026-11-15 — Publish completed Spinodal controls with both reference scopes

Both paired50k controls and the original final audit pass. Common-local phase
means are31.9216% Nonlocal and5.5838% FEM PINO; equal-node native-target phase
means are4.5990% and29.3864%. The independently checked native/local reference
gap is31.9633%. Publish the common-local comparison figures plus an explicit
same-metric cross-reference table; retain positive-time chemical diagnostics
alongside the full-time primary metric. Do not replace defaults or promote
native fitting accuracy as local-PDE accuracy. One reused8geometry cohort and
one initialization remain explicit. Complete parent times are8086.912901s and
6852.669361s on the same GPU. No AD restart, Git or deployment follows.

The automatic figure run fails only because its PDF-edit probe recognizes
Local AD and joint-query legends, not the declared Nonlocal/FEM pair. Both
queues are terminal. Extend that visualization-only probe for the explicit
Nonlocal plus FEM PINO label pair; retain all original label/font/size gates
and render to a new external output directory. Keep the failed output intact
and validate all three supported legend formats. No training source or numeric
metric changes. Relation:pino-three-method-suite; final.json and
artifacts/spinodal_final_reference_norms.json.

## 2026-11-15 — Defer the Spinodal nonlocal/local accuracy gap

The user accepts recording the substantial Spinodal spatial-model/discretization
discrepancy as future work and requests continuing the other experiments. Add
docs/TODO.md with measured native/local evidence and a future numerical horizon,
resolution and boundary study; do not launch it now or retune defaults. Complete
publication/verification of the existing five-case controls and two temporal
studies. This defers a new investigation, not the existing result figures and
documentation. Reject continuing to optimize Spinodal without a new request.
Relation:pino-three-method-suite; user instruction2026-11-15.

## 2026-11-15 — Publish time-fusion convergence against cold elapsed time

The user requests a wall-clock axis for both completed temporal studies and
authorizes committing/pushing their figures plus the other completed results.
Preserve all 41 actual errors per method and 64-case cohorts. Recover the
trainer-origin offset using the original launch-log birth time (opened before
Popen) and metric-file final write time; independently check the first metric
creation against its counter within 0.1 s. Preserve this filesystem evidence
in a direct-path JSON so later copies do not silently redefine the clock.
Electropolish adds its following local-monitor duration; Melting counters already
include evaluation. Place the existing final-weight observation at the measured
parent process exit to include final writes/teardown. These intermediate times
are reconstructed, not direct parent timestamps; do not claim subsecond accuracy.
Reject step-times-average-rate conversion, zeroing at the first update, and
retraining just for plotting. Fit the same log-LOWESS/bootstrap on actual elapsed
coordinates, retaining the raw observations and declared confidence scope.
Relation: pino-time-fusion-wall-clock; user annotation cbdbc624-890a-4dce-bc41-a701c923bffe.

## 2026-11-15 — Publish the completed comparisons and verify live cold-time figures

User-authorized publication committed the selected comparison implementations,
results, reproduction tools, README/site and figure pairs on dev e8ce417;
regular main merge e0e154c was pushed. Standalone sampling diagnostic scripts
and the separate sampling task update remain local. No raw checkpoints or
reference fields were added. Pages run 43693239443 passed build and deploy;
actual live temporal captions and four convergence assets match the selected
bytes. Archive the wall-clock/publication task and leave no active task.
Spinodal horizon/resolution/boundary research remains explicitly deferred.
Relation: pino-time-fusion-wall-clock; artifacts/pino_comparison_pages_publication.json.

## 2026-11-15 — Isolate the Melting hard-initial-field shortcut

The user requests a soft-initial-condition experiment to test whether the hard
lift masks method differences. Add an opt-in physical phase MSE on the same
uniform PDE core nodes at t=0, weight1, keeping the tanh mapping, transformed
PDE L1, online shapes, rolling cores, Adam and10k budget unchanged. Soft output
is tanh(raw); it contains neither pointwise prescribed latent initial values
nor a vanishing time multiplier. The prescribed phase volume still conditions
the encoder. Local AD differentiates only the learned field and keeps physical
Neumann MSE; known SDF jets are unnecessary. Reject retaining u0 in the output,
adding reference supervision, or changing defaults. Begin with equal explicit
weights and inspect separate initial/PDE losses before introducing balancing.
All64native references are monitored; the separate accepted local CG2 case
remains a qualified single-case diagnostic. Direct monotonic parent timestamps
record cold wall time; no reconstruction from average step rates. Four arms:
Nonlocal/FiLM, Local AD/FiLM, FEM PINO/FiLM, Nonlocal/joint query. Validate and
probe before launching; no Git/history authorization in this task.
Relation:melting-soft-initial-condition.

## 2026-11-15 — Repair only the soft-IC figure observer

The active goal is to monitor the existing four Melting runs through completion
and finish visualization. The trainer owner and its Nonlocal child are live;
the separate figure observer exited with AttributeError because this Python
build lacks os.pidfd_open. Preserve the failed record/log, select an explicit
60-second /proc PID-plus-start-ticks check for this observer, and reject PID
reuse/zombie states as live owners. This checks only process identity, not GPU
or training metrics. Do not restart or modify any numerical trainer. Final
render still requires a successful complete queue and paired audit. No Git
operations/default change. Relation:melting-soft-initial-condition active goal.

## 2026-11-15 — Keep soft-IC diagnosis separate from method ranking

The completed Nonlocal soft-IC run has17.46%native64phase error,6.09%at the
initial instant and19.19%over positive saved times, versus0.2860%for its matched
hard control. Continue the fixed four-arm budget; do not retune one method or
promote a new default based on this first outcome. Prepare fixedcase005physical
slices and direct initial-latent inference to distinguish initial-tail errors
from spatial discretization. The actual transformed PDE implies the homogeneous
reduction u_t=n2*tanh(u)-n3; physical near-solid deviations e=1-phi grow initially
at rate2(n3-n2) when spatial diffusion is omitted. Any illustrative scalar
zero-crossing calculation must be checked independently and labeled a reduced
model, never presented as an ellipsoid reference trajectory. Postprocessing
runs after all trainers to preserve measured time-cost conditions.
Relation:melting-soft-initial-condition monitoring/visualization goal.

## 2026-11-15 — Stop soft-IC Melting; switch temporal comparison to Ceramic

User abandoned the Melting soft-IC experiment, cleared that monitoring goal,
and requests Time-FiLM versus joint(x,t)query on Ceramic corrosion instead.
Stop verified owner702687/FEM748199and observer738336; retain all artifacts and
record cancelled_by_user. Only Nonlocal/AD finished; no four-arm result or
completed visualization is claimed. Verify actual PINN/PINO defaults still use
the exact initial latent lift; no reset or default change is needed. Archive
the stopped task. Explicitly switch the sole active task to Ceramic temporal
conditioning, preserving the two geometry context streams and successful
nonlocal/SOAP recipe. Reject continuing cancelled Melting work or reusing older
four-case monitoring as a full64case comparison. No Git operations authorized.
Relation:melting-soft-initial-condition closure;ceramic-time-fusion-comparison.

## 2026-11-15 — Match Ceramic temporal controls to the actual Adam default

Inspection corrects the earlier SOAP assumption: the selected Ceramic preset
uses Adam, width256, B4, Nt32, two heterogeneous attention blocks, three decoder
MLPs, rolling256cores and20k updates. Preserve dense_fixed spatial adjoints,
ordinary FP32/highest matmul and autotune0, which recovered the accepted result.
Joint-query control keeps both domain/wall condition streams, lifts and spatial
projection. Add a separate linear temporal projection before both attention
blocks, remove the FiLM module, and apply ordinary GELU decoder layers. The
sum of spatial/time projections is exactly a linear projection of concatenated
features; it does not introduce geometry-specific attention. Common backbone
parameters use identical keys; time-module parameter counts differ explicitly.
Use the existing64local-FEM bank at each evaluation, reporting equal-point
full-space-time channel norms as well as the historical weighted diagnostics.
Record direct parent cold elapsed time. Existing default architecture/checkpoint
leaves remain unchanged; opt-in comparison configs select the new branch.
Reject changing optimizer or physical IC/BC/PDE settings along with time fusion.
Relation:ceramic-time-fusion-comparison.

## 2026-11-15 — Use actual saved Ceramic times and a process-only figure observer

The64local-FEM bank contains11snapshots at increments0.1. Physical galleries
therefore select t*=0,0.2,0.5,0.8,1 before outcomes, replacing the prospective
quarter-time placeholders; no temporal interpolation or additional solve is
introduced. Accuracy uses all11snapshots. Firstfourcase selection is unchanged.
Wait for the finite training/audit owner by PID plus Linux start ticks; a CPU
observer checks only process identity once per minute and renders only after a
successful full paired audit. It neither polls metrics nor restarts trainers.
Reject treating compile duration as failure or publishing partial probe errors
as a trained comparison. The new FiLM first-step five losses and gradient
weights exactly match the accepted default run, supporting baseline fidelity.
Relation:ceramic-time-fusion-comparison.

## 2026-11-15 — Qualify actual joint-query memory rather than a conservative quota

First queue terminated after the joint probe completed26finite updates and
all64reference evaluations but exceeded the preselected75GiB active-memory
ceiling. This was an explicit guard rejection, not CUDA OOM or a nonfinite PDE.
XLA reports81.98GiB buffers after rematerialization; actual peak was not saved
because the first probe raised before writing its receipt. Preserve all failed
source/log/journal/observer files. No full trainer began.

The95.6GiBdevice has room to qualify a higher explicit ceiling. Probe again
with the entire persistent geometry bank and the trainer's compiled gather on
GPU, retaining B4/Nt32, physics, architecture, original90%preallocation and
all execution flags. Use an85GiBactive ceiling; persist measurements before
raising on any ceiling rejection. New finite queue is a separate02bundle;
do not modify the failed frozen source or restart a live process. This changes
resource qualification, not the paired training scheme. A real allocation
failure or insufficient headroom will require further action, not a silent
smaller batch/time sample fallback. Relation:ceramic-time-fusion-comparison.

## 2026-11-15 — Reuse accepted FiLM; run only the Ceramic joint-query arm

User explicitly requests avoiding redundant FiLM training and accepts different
monitor sizes. Stop verified02FiLM/owner/observer, retain every partial artifact,
and launch03joint-only from qualified frozen02source. Reuse the accepted
ceramic-default-fixed-adjoint-20261113-01 final20k model and its64local-FEM
evaluation. Historical monitoring is4development cases (not8),21records and
weighted norms; joint monitors64cases at41records. Convergence uses weighted
norms for both, explicitly different cohorts, with cold wall-time axes. Final
64case distributions use identical equal-point space-time channel norms.
Historical full run and current run use the same GPU model but differentUUIDs;
report that and differing monitoring overhead. Current-device paired probes
remain auxiliary speed/memory evidence. Reject fabricated64case historical
curves and unnecessary fullFiLM retraining. A new64caseFiLM run is conditional
on questionable comparison evidence, as authorized by the user. No default or
Git change. Relation:ceramic-time-fusion-comparison;03journal and02stopreceipt.

## 2026-11-15 — Require equal-point temporal curves; authorize a new64case FiLM run

After clarifying quadrature-weighted versus equal-point norms, the user requires
their original full-space-time pointwise L2 metric for all displayed comparisons
and approves retraining FiLM. Keep the live03joint trainer untouched; queue04
waits for completion, then starts cold20kFiLM with all64cases monitored every500
updates, matching joint. Reuse the qualified02numerical source and probes. Both
complete parent clocks include setup, compilation, evaluation, writes and exit;
same physicalGPU is checked beforeFiLM. The brief historical4case reuse plan is
superseded; its preserved final64 diagnostic is not the selected baseline.
Do not generate weighted convergence or pretend sparse checkpoints recover dense
histories. Remove the unused reuse-only renderer and attach the equal-point
figure observer to04. No new experiments beyond the authorized pair, default
changes or Git operations. Relation:ceramic-time-fusion-comparison;04journal.

## 2026-11-15 — Complete Ceramic temporal controls with the common64case metric

Both approved cold20k runs and the full paired input/final-field audit passed.
FiLM final mean4.09016%versus joint4.48324%; complete cold times2629.487s versus
12475.490s on the identical physicalGPU, ratio4.74446. NewFiLM reproduces all64
historical final prediction arrays exactly, while adding dense equal-point64case
histories and direct cold clocks. Keep FiLM defaults. Reject a universal or
cross-seed accuracy inference from this single common initialization and unequal
temporal-module capacities. Finalv2figures retain all actual observations,
95%whole-case intervals, final64violins and two4×5phase galleries; only an awkward
joint-label line break changed afterv1review. All visuals and PDF metrics/font
checks pass. Store direct provenance in artifacts/ceramic_time_fusion_validation.json,
record stable results in the exampleREADME, and archive the completed task.
No Git or website publication was authorized/performed. Relation:ceramic-time-fusion-comparison.

## 2026-11-15 — Publish the completed Ceramic temporal comparison

User accepts the final result and authorizes README/website publication,
commit and push. Select only the two statistical PDF/PNG pairs (337770bytes)
in the existing2MiB temporal collection; retain full field galleries externally.
Extend the publisher/site with explicit Ceramic20k/500step/64case checks while
preserving10k controls. Adapt existing reviewed provenance without redrawing;
check final norms, actual histories, frozen source and direct parent clocks.
Keep FiLM defaults, one-initialization/unequal-capacity qualifications and
historical three-method metrics separate. Reject uploading raw weights or
unrelated pending numerical investigations. Local9page build,394links and
asset-byte checks pass; proceed dev commit -> regular main merge -> main push,
then verify Pages and live files. Relation:ceramic-time-fusion-publication.

## 2026-11-15 — Verify Ceramic temporal publication and close the task

Committed the reviewed comparison and reproducible optional implementation on
localdev6180ce7, merged normally tomainfb45cf7 and pushed onlymain. Pages run
43727138734 passed build/deploy. Live index, Ceramic chapter and all four
statistical files match the selected build byte-for-byte. Final staged9page
build and395local links/anchors pass; temporal collection817465bytes remains
below2MiB. Preserve unrelated uncommitted investigations and all external raw
artifacts. Archive the publication task, clear active work and record the live
receipt; no default/training changes. Relation:ceramic-time-fusion-publication.

## 2026-11-15 — Isolate fixed condition-library size from spatial sampling

User requests64/128/256/512/1024fixed inputs at equal update budgets in2–3fast
cases. Use nested prefixes of one input-only master library, a common cold
initialization and identical test cohorts; retain time and core/halo resampling.
Ceramic is independently authorized and uses the accepted20kFiLM recipe. Add an
explicit optional fixed-geometry selector to the existing rolling producer:
geometry IDs never change, while spatial refreshes keep their existing clock.
Reject disabling all rolling work, changing PDEs/normalizations, or generating
positive-time training labels. Final sample error is the arithmetic mean of
per-channel equal-point full-space-time L2norms; plot64sample mean plus/minus
one sampleSD, not a seed-confidence interval. Additional-case scope is pending
clarification because Electro/Melting randomize initial fields, not domains.
Relation:fixed-condition-library-size.

## 2026-11-15 — Confirm two fast cases and four fixed-library sizes

User clarifies that initial conditions and domains both qualify; select only
Electropolish and Ceramic with64/128/256/512inputs. Defer1024unless later needed.
Keep10k/20kbudgets respectively,64established test cases at each observation,
and final-weight mean plus one sampleSD. Ceramic's first64known inputs reuse
the accepted original bank; larger banks are nested extensions. Electropolish
freezes coefficient triples from the existing accepted continuous rough-profile
prior, while keeping the existing shared prescribed-field evaluator and spatial
rolling sampler. Reference data remain evaluation-only. No new solves needed.
Relation:fixed-condition-library-size.

## 2026-11-15 — Launch the qualified fixed-library sweep

Nested input arrays/geometry identities and15focused tests pass. Input-only
preparation took1.38sfor512Electro profiles and127.13sfor512Ceramic geometries.
The frozen finite owner857580qualified both largest libraries on the existing
GPU: Ceramic26updates/full64inference peak20.87GiB, Electro51updates including
spatial rolling/full64monitoring peak12.02GiB. It has started coldElectro64,
then runs the remaining7arms serially with final independent audits and a
mean±one-sampleSD figure. Preserve compiled qualification evidence and existing
owner; no duplicate/retry or default/Git change. Relation:fixed-condition-library-size;
/root/autodl-tmp/tf-logs/fixed-condition-library-20261115-01/journal.json.

## 2026-11-15 — Preview phase-error-ranked main figures

User explicitly requests best/middle/worst sample galleries while the fixed-library
sweep continues. Rank only physical phase using equal-point full-space-time L2;
select lower median actual sample for even cohorts, with sample-ID tie breaking.
Retain each original main checkpoint and reference method, use reserved cohorts,
and report their actual sizes. Expand existing final-checkpoint inference on CPU
where cached 64-case references exist. Reject mixing development geometries into
the Channel test ranking, ranking only displayed snapshots when denser data exist,
or using channel-averaged/slice-only scores. Preview only; no public asset or Git
change. This explicit requested ranking supersedes the plotting guide's general
prohibition on selecting examples by outcome, with all scores disclosed.
Relation: fixed-condition-library-size concurrent figure sidework.

## 2026-11-16 — Complete ranked previews and retain original-backend Melting inference

Five phase-only galleries now rank complete declared cohorts64/64/8/3/64,
select best/lower-central/worst actual samples and retain old main checkpoints.
User confirms GPU use; reject the MeltingCPU preview because its small absolute
backend drift can change the ranking at these very low errors. Frozen/currentCPU
outputs match exactly, but GPUreplay matches10historical fields within1.431e-6.
Use the qualifiedGPU64rank and record the56.765sinference plus short training
overlap; no universal inference-backend equivalence or isolated timing claim.
Native nonlocal targets remain explicit forMelting/Spinodal; do not mix the
Channel development geometry into its3reserved cases. Retain true disappearance
at finaltime forMelting52. All15mesh frames use edge-basedLorensen extraction;
nonempty surfaces pass closure andzero-level checks, without smoothing.
203metric checks, five visual reviews, embedded5–7ptfonts and disposable PDF
text/formula editing checks pass. Preview only; public assets/defaults/Git
unchanged. Parent fixed-library task remains active with its existing owner.
Relation:fixed-condition-library-size; artifacts/pino_ranked_main_preview.json.

## 2026-11-16 — Integrate accepted ranked main galleries into README and report

User accepts all five previews and requests README/website updates. Replace the
existing single PDF/PNG pair per example, retain stable asset URLs and copy exact
approved bytes. Declare best/lower-median/worst phase-only full-space-time ranking,
cohort sizes64/64/8/3/64, actual sample IDs and reference methods in captions.
Retain original main checkpoints and separate historical/current SOTA metrics.
Use explicit source paths and rank metadata in publication manifestv2; no new
figures, raw data, numerical defaults or training. Keep parent library task active.
Commit/push/deployment are not part of this current-turn authorization under
AGENTS.mdsection4; finish and validate local integration first.
Relation:fixed-condition-library-size; pino_ranked_main_preview.json.

## 2026-11-16 — Validate local ranked-gallery integration

The accepted5ranked galleries replace existing main assets in place, with exact
PDF/PNGsource identity and7,022,408bytes total. Five exampleREADMEs, overview,
website chapters and shared guides agree on phase-only full-space-time ranking,
lower-central sample selection and64/64/8/3/64cohorts. Historical main checkpoints
and references remain separate from current-default comparisons. Manifestv2
uses direct source paths and explicit ranking metadata. Build9pages,395local
links/anchors, all10asset identities/dimensions and invalid-selection rejection
pass. Keep original preview provenance and external raw arrays. Local integration
is complete; no commit, push or livePages deployment because this turn did not
authorize those operations. Background fixed-library owner continues unchanged.
Relation:artifacts/pino_ranked_main_publication.json; fixed-condition-library-size.

## 2026-11-16 — Complete the fixed-library comparison without discarding poorly converged arms

All eight original cold budgets and64case final audits completed. Retain every
endpoint: Electro64/128/256/512means12.8724/2.6613/2.8755/2.0137%; Ceramic means
5.1984/32.7932/32.4830/32.7915%. The larger Ceramic banks did not recover by20k.
Input integrity and identical initialization checks do not establish a cause for
poor convergence or a general library-size law. Reject selecting replacement
seeds, hiding failed-to-converge arms, or changing defaults from this single run.
Deliver original means±one across-sample SD with complete cold times, direct
inputs/configs/weights and editable170mmPDF/PNG; archive the finished study.
The renderer now also accepts complete journals for reproduction and verifies
passed final-budget audits. No further training, publication or Git action.
Relation:docs/tasks/archive/fixed-condition-library-size.md;
artifacts/fixed_condition_library_results.json.

## 2026-11-16 — Defer Ceramic stability and extend Electropolish with32and online

User explicitly defers the Ceramic recurrence of poor convergence; record direct
evidence and future diagnostic scope inTODO without launching work. Add exactly
two Electropolish cold10k runs: nested fixed32and continuous online, retaining
seed42, frozen source, shared prescribed-input arithmetic,64test monitor and
rolling core/halo. The currentRTX6000D differs from the priorRTXPRO6000; both new
arms share the current device, but historical timing comparisons are qualified.
Online being best is a hypothesis, not a selection criterion; reject retuning,
extra seeds or retrospective best-checkpoint selection to force that outcome.
Relation:docs/tasks/electro-library-extension.md; docs/TODO.md.

## 2026-11-16 — Run the two Electropolish extensions concurrently

User clarifies timing is not the objective, accepts the newGPU and permits
parallel execution if memory allows. Identical-shape prior active peak12.02GiB
per arm fits two40%reservations on the85,651MiB RTX6000D. Launch exactly the two
cold10k jobs concurrently, with one finite owner, shared frozen source and
unchanged numerical controls. Final GPU inference is serial after training;
CPU audits verify64case metrics and actual draws. Full cold times include
contention and must not be described as isolated performance. Preserve all
outcomes; no retries/seed selection to favor the online hypothesis.
Relation:docs/tasks/electro-library-extension.md.

## 2026-11-16 — Extend only the new Electropolish controls to15k and publish completed evidence

User requests15kfor fixed32/online before deciding on reruns of older library
orFiLMcontrols. Stop/preserve the just-started10kattempt and cold-start15k
with a10kcheckpoint; this avoids inventing optimizer/GradNorm resume state.
Keep original per-step exponentialLR and deterministic draw prefixes, and compare
10k/15kon the same64references. No20kor older-arm retraining yet. Concurrent
execution remains authorized. Separately publish completed library-size results,
accepted ranked galleries and deferredCeramicTODO. Current-turncommit/push
authorization followsdev→commit→main→regularmerge→pushmain; pending15kresults
remain explicitly unreported. Relation:electro-library-extension; Pages publication.

## 2026-11-16 — Publish completed library comparison and ranked galleries

User-authorized publication follows dev1d3e68a → regular main mergeb752981 →
origin/main. Include all eight audited endpoints, preserve poorly converged
Ceramic arms and the deferred stability TODO, and label15kElectropolish results
as pending. Publish only the selected12PDF/PNGassets with direct provenance;
raw fields/weights/logs and unrelated stopped experiments are excluded. Staged
nine-page build,405local links,12asset identities and18liveHTML/asset comparisons
pass. Pages43808630409build/deploy both succeeded. Reject promoting a new default
or selecting an intermediate15kcheckpoint based on this publication. Record live
verification separately from the earlier dated local-only gallery receipt.
Relation:electro-library-extension; artifacts/fixed_library_pages_publication.json.

## 2026-11-16 — Recover the incomplete15kpair after CUDA graph capture failure

At13:19Asia/Shanghai the online trainer failed after its9900update log with
CUDA_ERROR_STREAM_CAPTURE_INVALIDATED; the owner terminated fixed32. Last common
64case evaluation is9750, not a completed10kor15kresult. No intermediate model or
optimizer checkpoint exists, so exact continuation is unavailable. Preserve the
failed bundle and its logs; the specific driver/runtime trigger is unestablished.
No logged NaN or OOM establishes a numerical divergence or capacity failure.

Complete the previously authorized15kpair through one manually diagnosed cold
recovery, serial online then fixed32, with identical frozen numerical source,
seed, LR, sampling and64case monitoring. Explicitly disable CUDA command buffer
capture with XLA_FLAGS=--xla_gpu_enable_command_buffer=; this is the OpenXLA
runtime baseline documented at https://openxla.org/xla/command_buffer_tutorial.
Record the execution change; reject silent retries, overwriting the failed run,
resuming from model_initial as though it were9750, or changing precision/losses.
Keep10kcheckpoint and15kfinal audits. No20kor older controls, no Git publication.
Relation:electro-library-extension; recovery bundle15k-20261116-02.

## 2026-11-16 — Complete Electropolish library and time-fusion controls at15k

User authorizes cold15kfixed64/128/256/512controls followed by a15kjoint(x,t)
query control, then updated figures/README/site and commit/push. Extend the
existing active task. Reuse the completed recovery online decoder-FiLM15kand
current fixed32run; do not duplicate them. Queue five new trainers only after
the current owner finishes its independent audits. Preserve nested prefixes,
seed42, all64local-FD tests every250steps, rolling spatial pool, original LR and
numerical source. Use the sameGPU/driver and runtime_serial capture-disabled
execution for all arms; do not overlap GPU jobs in a wall-time comparison.

Render Electropolish alone: fixed32/64/128/256/512final15kchannel-mean error versus
count, mean±one across-sample SD, with the continuous-online15kmean/SD as a
separate reference band. Remove the combined Ceramic library figure from public
README/site display, retaining all historical Ceramic evidence and stabilityTODO.
Replace the Electropolish temporal convergence/distribution with the15kpair;
retain other examples' figures. Use actual cold parent process duration and
filesystem-calibrated trainer observations as for the previous accepted curve;
no step-rate estimates. Preserve solid raw curves,log-LOWESS and whole-trajectory
pointwise95%bootstrap intervals. Reject mixing10k/15k endpoints, new seeds,
changing defaults, or publishing incomplete/unaudited results.
Relation:electro-library-extension; user goal includes dev→main regular merge/push.

## 2026-11-16 — Complete and select the15k Electropolish controls

All seven declared cold15k trainers and reloaded10k/15k64case field audits pass.
Fixed32/64/128/256/512channel means are16.44550/12.27110/5.45571/2.12162/2.02321%;
continuous online gives1.53351%. Preserve all endpoints. The earlier10kruns used
a differentGPU/runtime; within-run checkpoints, not old/new run differences,
support budget comparisons. Do not infer overfitting or a universal library-size
law from the test errors alone. Ceramic remains deferred and its library graph
is removed from current display, with historical data/assets retained.

Paired online FiLM/joint15kmeans are1.53351%/1.69628%, cold1283.698/2146.986s;
shared initial backbone, actual condition/time/core draws and numerical source
match. Temporal capacities differ. Serial execution uses the sameRTX6000D,
driver and capture-disabled flags. No speed estimate excludes initialization,
compile, monitoring, output or teardown. Earlier internal autotuning warnings
did not stop the jointrun or invalidate the independently measured parentclock.

Select the reviewed Electropolish-only mean±sampleSDplot and updated temporal
raw/LOWESS/95%trajectory-bootstrap curves plus final componentviolins. Preserve
final weights,64case equal-point physical space-time norms, embedded editable
Helvetica PDF/PNG and direct provenance. Explicit10k→15ksupersession is separate
from unchanged-data restyling; idempotent selected-publication checks pass.
Production defaults, physical main galleries and other examples remain unchanged.
Relation:electro-library-extension; final15k manifests and authorizedGit/Pages.

## 2026-11-16 — Verify and archive the Electropolish15k publication

Publish throughdevddbad55→regularmainmerge28e6917→origin/main. Pages43833413120
completedbuildanddeploysuccessfully. Verify9liveHTML/PDF/PNGresponses against
the stagedselectedbuild, in addition to9pages/402locallinksand6assetbytechecks.
Do not equate a localbuild or successfulpush with proof of liveupdatedfigures.
The three selectedPDF/PNGpairs total375662bytes; no weights/rawfields enterGit.

Archive the completed task and clear the active dashboard. Preserve unrelated
softIC/core-halodirtywork and all defaultnumericalsettings. Keep historical
Ceramicstatisticsandold10kprovenance, while currentREADME/site show the new
Electro-only15klibraryplot and updatedtemporalfigures. No furthertrainingqueued.
Relation:docs/tasks/archive/electro-library-extension.md;
artifacts/electropolish15k_publication.json.

## 2026-11-29 — Publish current online Spinodal settings and independent FEM64 evidence

The user requests README/site synchronization and a main push, with online
rolling geometry as the preferred common workflow. Feature the already
validated cold width38420k/14k JVP result and the untouched64-case FEM
acceptance. Preserve its4.6871%mean,11.9636%worst,44/64below5%,uncertain paired
gain and distinct native monitoring/selection/test roles. Keep historical
native8and fixed-pool controls as evidence rather than claiming a stable
ranking. Scope the release to Spinodal content, reproduction and publication
assets; preserve all unrelated dirty research work. Production defaults and
new experiments are outside this publication.
Relation: spinodal-online-publication.

## 2026-11-29 — Verify the published online Spinodal result

Scoped dev 97f7e63 was merged to main 7f45d1e and pushed. Pages run 46274291686
built and deployed the exact release successfully. The clean tree passes
9 pages, 422 local links and 12 focused tests; live overview/case/training
pages and six PDF/PNG assets return HTTP 200 and match approved bytes.
Publish the current online workflow and FEM64 evidence with its tail and
uncertainty limits, while retaining historical controls. All unrelated
drafts remain intact. A documentation-only follow-up records verification
and closes the task; no further experiment, default change or publication
remains queued.
Relation: spinodal-online-publication.

## 2026-11-30 — Archive the historical Spinodal FEM display

The overview still presents the original eight-case comparison as a current result. Feature the frozen online model on 64 independent FEM geometries, explain the spatial improvement using the matched six-case direct integrations, and link the historical eight-case data for reproduction. Showing the old tables and plots alongside current performance obscures which graph and cohort they measure.
Relation: spinodal-website-historical-fem.

## 2026-11-30 — Publish case results with the model, metric and evaluation cohort

Use accepted results from completed studies for the report. Keep the selected production recipe distinct from comparison runs, and keep the numerical sources and published figure pairs alongside the new results. The user authorized a main push and live verification of the Spinodal correction and other stale results.
Relation: website-results-audit.

## 2026-11-30 — Verify the live case chapters at the deployed revision

Pages deployed main 3329dca. The public overview and Spinodal chapter omit the superseded FEM tables and figures. All nine HTML pages and 62 linked PNG/PDF files matched the clean build. Retain the historical data link and the unsuccessful coarse BDF2 result in its own Ceramic study. The deployment receipt closes website-results-audit.

## 2026-11-30 — Give the README and website the same historical Spinodal reference

Point both current READMEs to the immutable eight-case comparison already linked by the website. Show the current rolling PINO on 64 previously unused geometries and the change in direct-solver error on six matched geometries. Keep experimental controls identifiable by cohort, metric and budget in the five example READMEs.
Relation: readme-results-sync.

## 2026-11-30 — Verify the public README rendering and the archived tables

The eight README blobs and their GitHub rendering were verified on main after the push. Both current Spinodal result displays and the pinned historical tables and figures resolved. The figure-index-triggered Pages deployment succeeded. This closes readme-results-sync.

## 2026-12-01 — Pair each evolution figure with evidence from the same cohort

Use the five principal PINO cases in the repository overview. Select three
actual inputs by best, lower-central and worst full-trajectory phase error on
the case's stated reference. Use the 64-geometry independent FEM cohorts
for current Spinodal and the three-method Ceramic comparison. Preserve the
three-geometry channel cohort and display all its saved times in the
companion. Relation: pino-case-coverage.

## 2026-12-01 — Show terminal phase or front across evaluation geometries

Use fixed, error-independent geometry selection for the terminal field
companions. Show the complete three-geometry channel cohort and retain the
Ceramic spacing-stratified sample. Report the between-geometry spread of
full-trajectory phase error separately with empirical intervals and their
sample counts. Relation: pino-terminal-companions.

## 2026-12-01 — Use one overall descriptive violin figure for the field galleries

Show all 259 full-trajectory phase errors grouped by the five case cohorts.
Smooth the four 64-geometry cohorts in log-error space and show the three
channel observations individually. Place the terminal fields or interfaces
in each case chapter. The user selected a violin summary without a training
threshold in the artwork. Relation: pino-terminal-companions.

## 2026-12-01 — Compare physical trajectories and use FEM to select channel passage

Use full-volume solid fraction for Melting and measured front roughness
and recession for Electropolish across all 64 inputs. For Channel, choose
one common time by the smallest mean physical distance of the three FEM
droplet centroids to the midpoint. Keep the original reserved cases separate
from new coefficient draws when quoting test size and computing budgets.
Relation: pino-physical-companions.

## 2026-12-01 — Match all 24 mid-channel PINO fields to refined local FEM

Use all previously frozen draws 3–26 and time 4, selected on the three older
references before viewing any new FEM outcomes. Use a single physical-field
panel per geometry with a PINO background and the matched FEM zero-phase
contour. Apply the original spatial/time reference checks to the 24 cases.
Keep IDs 0–2 as a historical cohort. Relation: pino-physical-companions.

## 2026-12-01 — Number the held-out channel figures from 01

Use the frozen draw order for public sample numbers 01–24 in both channel
figures. Keep the original draw identifiers in the measurement tables so each
sample can be traced to its FEM files. The sequential labels give readers a
stable lookup across figures without shuffling or drawing new geometries.
Relation: channel-figure-sample-numbers.

## 2026-12-07 — Test natural scalar diffusion in the open two-phase channel

Keep the cold 20k rolling geometry/time stream and the existing momentum, inlet, advective transport and traction formulations. Replace the scalar Neumann penalties by a symmetric positive nonlocal exchange restricted to the fluid, use a prescribed inlet reservoir, and apply the scalar PDE to the free wall and outlet nodes. A globally closed graph would also close the prescribed inlet. Deleting penalties from the old moment-corrected strong derivatives would leave the wall unconstrained. Shard the geometry batch across two GPUs and combine its gradient before the single SOAP update. Match the previous development FEM evaluations at every 500 steps and compare final checkpoints on the frozen 64-case cohort. [Experiment](tasks/archive/channel-natural-neumann-dual.md).

## 2026-12-07 — Retain the explicit Neumann channel model as the coupled-field reference

Keep the new natural scalar closure available as an opt-in physics control. Its 64-case mean phase error is 1.6717% versus 1.7173% for the explicit baseline. All 64 velocity errors and 55 of the 64 pressure errors increased. The free-node diffusion budget closes to roundoff, and the independent continuous-field wall-flux RMS on the development geometry is 9.50 times the explicit value. These observations support retaining the published baseline for coupled accuracy. [Paired evaluation and boundary diagnostics](tasks/archive/channel-natural-neumann-dual.md).

## 2026-12-07 — Feature natural scalar no-flux in the two-phase report

Use the natural-closure checkpoint for the website's channel results, galleries and cross-case summaries. It shows how the same visible-pair treatment of insulating scalar boundaries works in a channel with an open outlet. Keep the explicit-Neumann checkpoint as the paired coupled-field accuracy control, and report the velocity, pressure and classical wall-flux tradeoffs alongside phase accuracy. The report selects the natural recipe by its named configuration. [Paired training study](tasks/archive/channel-natural-neumann-dual.md).

## 2026-12-10 — Fix the ranked Spinodal gallery phase scale

Use −1 and 1 as the color limits for the five-time main figure and its 24-geometry companion. Previously the renderer rounded the largest observed absolute prediction up to the next tenth, giving 0.9 for this cohort. Rank-only row labels keep the draw IDs in the caption. [Figure verification](tasks/archive/spinodal-figure-scale.md).

## 2026-12-11 — Check Melting against local Cartesian finite differences

Use the saved 64-case native bank for the prescribed ellipsoids and five times.
Solve the same local PDE as the archived CG2 control with centered
second differences and mirrored Neumann ghost nodes in float64. A nested
128-to-255-node refinement compares the same physical points without
interpolation. Using the native graph weight as the candidate would replay
the graph's smaller interior diffusion. Keep its weight and edge closure for
separate controls, and check the archived case 005 FEM field on its saved
points. Reuse the time-refined native trajectories rather than starting a
second bank generation. [Task](tasks/archive/melting-fd-reference.md).

## 2026-12-11 — Score the selected Melting PINO against both reference banks

Use the current overview's final rolling-pool 10k checkpoint and all 64
published inputs and times. Evaluate the same physical phase prediction
against the FD and direct fields at their common points, and replay saved
volume predictions to anchor the existing baseline. Use the original
five-frame norm per geometry and the frame at 5 s. Subtracting the
FD–direct reference norm from the old PINO norm would discard the spatial
alignment of the two error fields. [Task](tasks/archive/melting-pino-fd-evaluation.md).

## 2026-12-11 — Reassess matched Melting operator ablations on FD64

Score the saved terminal models and the reported cold10k midpoint and
late pool checkpoints on the paired 64 volume trajectories. Reuse original
predictions for every covered input and fill earlier eight-case studies
through frozen 1024-point inference. Keep their separate original-cohort
scores to distinguish the reference change from extending the test set.
The archived Soft-IC FEM trainer completed step 10000 before the owner
stop record, so its final weights and complete prediction bank qualify.
The Soft-IC joint-query arm lacks a formal checkpoint. The single-sphere
and interface-thickness controls use a different geometry and sometimes a
different interface width or time horizon. The ellipsoid FD bank cannot
score those controls. [Task](tasks/archive/melting-ablation-fd-evaluation.md).

## 2026-12-11 — Promote independent FD for the Melting ellipsoid evaluation

Use the validated local 128³ FD bank at nondimensional step 0.0125 for
the existing 64 test ellipsoids and solve the two existing monitor inputs
with the same discretization. Preserve the held-out input ordering and the
archived direct-reference banks and configurations. Rank the current
gallery by FD phase error and use its saved fields for outlines and volume.
Two earlier training histories store only scalar errors relative to the
direct graph. Display measured physical-time FD errors from the checkpoint
fields for these ablations and retain the old histories as historical
figures. [Task](tasks/archive/melting-fd-promotion.md).

## 2026-12-11 — Label the Melting contour as the reference interface

Use the requested solver-agnostic legend on the ranked main figure and
keep local FD provenance in the caption. Name the seed-42 time-ablation
JVP checkpoint separately from the seed-43 selected rolling-pool model
in the time-derivative caption. Both errors use the same local FD64
reference and five-frame phase norm. [Task](tasks/archive/melting-reference-legend.md).

The user subsequently chose to leave the time-derivative caption as written.
The JVP checkpoint distinction is explained in the reply and task record.

## 2026-12-11 — Compact the cross-case phase violins

Use a 135 × 68 mm canvas with the established Helvetica text sizes.
Remove redundant sample counts from the plot and shorten the displayed
case names to Spinodal and Two-phase flow. Preserve the existing case
keys and observations in both data exports for reproducibility and the
cross-case validator. [Task](tasks/archive/case-phase-violin-layout.md).

## 2026-12-18 — Complete the four Case II cells with the original trainer

The user selected the blue-green design and just the missing seed-42
controls. The working trainer, operator data, spatial sampling and online
condition sources have changed. Use a read-only Git export at 0d3dba8
in a new study directory. Its 29 recorded training files match both
original same-grid controls byte for byte. Keep the working tree intact,
use each baseline's saved settings and vary the radius, required graph
capacities and output location. Retain final 10k scores only. Use a fixed
0.015 horizon for panel (c) to compare the same three grids as panel (a).
[Sweep completion](tasks/archive/horizon-complete.md).

## 2026-12-18 — Retain the selected Case II figure and its data in Git

Use the existing study assets directory for the approved PDF, preview,
LaTeX and both CSV tables. The local reports directory is ignored and
contains other drafts. Keep the raw training fields and checkpoints in
their existing external locations. Include the four audited evaluations
and the scripts that reproduce the [completed sweep](tasks/archive/horizon-complete.md).
