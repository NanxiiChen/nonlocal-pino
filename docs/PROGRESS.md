# Project Progress

## Current state

**Active task:** None.

The [completed Case II horizon sweep](tasks/archive/horizon-complete.md)
fills the four missing seed-42 settings in the 3 × 6 matrix. At fixed
horizon 0.015, the means fell from 4.398% to 3.355% to 2.476%. All
64 profiles improved between the coarsest and finest grids.

The [compact cross-case violin update](tasks/archive/case-phase-violin-layout.md)
uses a 135 × 68 mm canvas and the original 6–7 pt text sizing. It shows
Spinodal and Two-phase flow on the axis without repeated sample counts.
Both 320-row data exports passed byte-for-byte comparisons.

The [Ice Melting legend revision](tasks/archive/melting-reference-legend.md)
sets the main figure legend to “reference interface”. The JVP ablation
and ranked operating checkpoint use the same FD metric with distinct weights.

The [Ice Melting FD reference and figure update](tasks/archive/melting-fd-promotion.md)
uses local FD for two monitoring inputs and 64 test ellipsoids. The selected
PINO averages 0.2244% pooled and 0.2837% at 5 s. The ranked gallery, companion
figures, cross-case distributions and five ablation pairs are updated in the
locally verified report.

The [ice melting ablation FD reassessment](tasks/archive/melting-ablation-fd-evaluation.md)
scores 33 archived checkpoints on the paired 64 ellipsoids. With FD, the
pooled leaders change from BDF2-200 to JVP and from Local AD to FEM PINO in
their matched groups. The three soft-IC endpoints remain above 16.6%.
[All paired results](../artifacts/melting_ablation_fd_evaluation.json).

The [selected ice melting PINO reassessment](tasks/archive/melting-pino-fd-evaluation.md)
replayed the 10k checkpoint and scored the same 64 predictions. With the
FD reference, five-frame volume error changes from 0.0980% to 0.2244%
and the 5 s volume error changes from 0.1588% to 0.2837%.
[Per-case results](../artifacts/melting_pino_fd_evaluation.json).

The [ice melting local FD comparison](tasks/archive/melting-fd-reference.md)
covers all 64 held-out ellipsoids. The five-frame FD versus direct gap is
0.1425% on the volume sample and 0.3230% on the central slice. Three nested
grid checks resolve the difference. On case 005, the local FD versus archived
CG2 gap is 0.0106% on the volume sample. [Results](../artifacts/melting_fd_reference_results.json).

The [redrawn Spinodal phase gallery](tasks/archive/spinodal-figure-scale.md) uses rank-only row labels and a fixed −1 to 1 phase scale shared with the 24-geometry companion. Both figures and their captions passed local website verification.

The [two-phase website report](tasks/archive/channel-natural-website.md) and [README comparison figures](tasks/archive/channel-natural-comparison-links.md) feature the [natural scalar no-flux channel experiment](tasks/archive/channel-natural-neumann-dual.md), trained for 20,000 updates on two RTX 6000D GPUs in 4.76 hours. On 64 held-out FEM channels its mean phase error was 1.6717% (explicit control 1.7173%). Velocity error increased from 1.5754% to 1.8286% and pressure error from 7.5439% to 10.0961%. Use the named natural-flux training configuration to reproduce the featured result. [Results and provenance](../artifacts/channel_natural_neumann20k.json).

The earlier [physical-gallery study](tasks/archive/pino-physical-companions.md)
pairs all 24 held-out channel PINO fields with independently verified FEM
interfaces at time 4. Mean relative phase error is 2.2281% at that frame and
1.7016% over 13 frames. The 72 reference solves and checks took 58 minutes
with 16 CPU workers. The overall violin now includes 280 trajectories.
[The two channel figures use sample numbers 01–24](tasks/archive/channel-figure-sample-numbers.md).
[Figures, measurements and reproduction](../assets/pino-case-coverage/README.md).

All five main cases now pair five-frame phase evolution for the best, middle
and worst sample with a companion drawn from the same cohort. Sample IDs,
references and downloads are in the [figure index](../assets/pino-case-coverage/README.md).
The [verification record](tasks/archive/pino-case-coverage.md) covers all ten
plots in the case READMEs and the locally built website.

The repository landing page, five case READMEs and two figure indexes match the
published report. GitHub's rendered Spinodal and landing READMEs show the
independent FEM64 result and link to the archived eight-case comparison.
[README publication and verification](tasks/archive/readme-results-sync.md).

The five-case results audit is published. The overview and Spinodal chapter
display the FEM64 result and link the earlier eight-case comparison in the
archive. The report includes the completed temporal and geometry controls
for Electropolish, Melting and Ceramic, and clarifies the Channel timing.
[Verified publication](tasks/archive/website-results-audit.md).

The current online Spinodal result is published in README and the technical
report: independent FEM64 mean 4.6871%, worst 11.9636%, and 44/64 below 5%,
with the uncertain paired gain retained. Pages run 46274291686 deployed
main 7f45d1e; three live pages and all six PDF/PNG assets pass exact verification.
[Publication record](tasks/archive/spinodal-online-publication.md).


The completed online Spinodal coarse/fine study uses width384,JVP and rolling
geometry in5h58min. Fresh64-case independent FEM acceptance gives4.6871%mean,
9.0438%P95,11.9636%worst and44/64below5%. The paired fixed-pool mean is5.0250%;
its0.3379percentage-point gain interval spans zero. All references and raw
audits pass. The existing result is now published on Pages; no training or
production default change is queued.
[Full64-case evidence](tasks/archive/spinodal-unseen64-fem.md).

[Completed task](tasks/archive/electro-library-extension.md) ·
[Verified deployment](../artifacts/electropolish15k_publication.json).

All seven cold15k trainers, saved10k/15k reloaded-weight inference and independent
64case physical-field/sampling/source audits passed. Fixed initial-profile counts
32/64/128/256/512give final channel means16.4455/12.2711/5.4557/2.1216/2.0232%;
continuous online gives1.5335%. This is one initialization, not a universal
library-size law. All controls retain rolling spatial core/halo sampling.

Paired online FiLM/joint-query final means are1.5335%/1.6963%. Complete cold times
1283.698/2146.986s, warm medians63.41/113.63ms, active peaks12.03/31.59GiB on the
sameRTX6000D. Shared initial backbone and actual condition/time/core draws match;
temporal capacities differ. Both final weights and every61×64monitor record are
qualified. No experiment, figure owner or extra queued training remains.

Three reviewed editablePDF/PNG pairs (375662bytes) update example/rootREADME and
website: Electropolish-only library mean±sampleSD, cold-time raw/LOWESS/95%interval
curves, and final componentviolins. Ceramic library plots are removed from current
display; historical outcomes/TODOremain. Defaults and physical main galleries
are unchanged. Raw fields/weights remain external at explicit recorded paths.

Contentdevddbad55→regularmainmerge28e6917→origin/main. Pages43833413120passed
build/deploy. Staged9pagebuild,402local links,6source/repository/site asset matches,
and9liveHTML/PDF/PNGbytechecks passed. The task is archived; no resume work remains.

## Qualifications and deferred work

- [Research TODO](TODO.md): Ceramic training stability and Spinodal discretization gap.
- [Stopped core/halo work](tasks/pino-unified-rolling-core-halo.md): no new launch.
- [Stopped Melting soft-IC](tasks/archive/melting-soft-initial-condition.md): hard-IC defaults retained.
- [Comparison guide](PINO_COMPARISON_FIGURES.md): exact cohorts, local/native references,
  metric definitions and complete cold-time scope. No cross-seed accuracy/speed claim.
- Unrelated dirty soft-IC/core-halo diagnostics were preserved outside this commit.

## Navigation and memory

- [Decisions](DECISIONS.md), [development](DEVELOPMENT.md), [plotting](PLOTTING_GUIDELINES.md).
- [Library15k results](../artifacts/electropolish_library15k_results.json),
  [temporal figures](../artifacts/pino_time_fusion_figures.json),
  [cold clock evidence](../artifacts/pino_time_fusion_wall_clock.json).
- [Earlier publication/history dashboard](tasks/archive/project-progress-through-20261116-1435.md).
- [Migration/recovery rules](migration/VALIDATION.md).

Session memory changes:PROGRESS,DECISIONS,archived Electropolish task and the
archived prior dashboard. Deployment receipt contains the direct validation paths.
