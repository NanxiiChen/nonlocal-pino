# Publish the current online Spinodal result

## Goal and acceptance

The user requests updating README and the existing technical-report website
with the completed online rolling geometry result, then pushing. Follow the
repository dev -> commit -> main -> regular merge -> push origin main flow.
Publish the width384 cold coarse/fine JVP setting and fresh64 FEM evaluation,
with the unchanged-geometry-prior scope, tail errors and uncertain paired gain.
Online geometry is the preferred common workflow; fixed-pool results remain
historical controls. No new experiment or production default change is part
of this publication.

Acceptance: current results/settings appear consistently in README, case
chapter and overview; selected PDF/PNG assets and numerical provenance are
tracked and verified; the exact release tree builds and all local links pass;
only the Spinodal publication is committed, preserving all other dirty work;
main is pushed and the deployed Pages content/assets are verified.

## State, blocker and next action

Active on2026-11-29 Asia/Hong Kong. Main and dev have identical committed
trees; main=f1ac4ec and dev=a057869. Origin is the repository's own
`https://github.com/NanxiiChen/nonlocal-pino.git`. The worktree has many
uncommitted changes from other studies, including website build/overview
drafts. The index is empty. Use a clean release view for scoped build and
staging rather than including unrelated drafts. No blocker is known.

README, overview/case/training chapters and three shared PDF/PNG pairs are
updated. The clean release tree builds nine pages and passes422local links,
graph-math rendering checks, all64statistics/asset-hash checks and12focused
tests. The release contains71Spinodal publication/reproduction files, about
3.72MB, including1,634,476bytes of curated figures under a separate2MiBbudget.
No weights, raw fields, caches or unrelated case drafts are selected.

Exact resume: `/tmp/spinodal-publication-jletwac1/release` is the clean
release view; `release-files.txt` lists selected paths and `before/` preserves
the38preexisting tracked drafts. Stage exactly this release content, commit
ondev, preserve overlapping draft files during the main merge, push main,
then verify Actions and live Pages. Deployment verification remains pending.

## Fixed evidence

Current model: width384, seed42, fresh SOAP, JVP, rolling1024 slots with
32replacements per100updates,20k at delta0.032/h0.024 then14k at0.016/0.012.
Training5h58min. New64FEM mean4.6871%,median4.1328%,P95 9.0438%,worst11.9636%,
44/64below5%. Mean95%interval4.1927–5.2217%. Paired historical fixed-pool
mean5.0250%;gain0.3379percentage points,95%interval−0.0393 to+0.7257,
34improve/30worsen. All64 are outside training and native selection.
References:204 independent FEM integrations,6 spatial refinements,2h7m30s.
All numerical, physical, raw-array and figure checks already passed.

Raw figures/data: `reports/spinodal-unseen64-fem-20261129/`.
Primary/paired artifacts and archived online/FEM tasks are present locally.
No weights, raw fields or environment/font binaries should enter Git.
