# Publish the current online Spinodal result

## Goal and acceptance

The user requests updating README and the existing technical-report website
with the completed online rolling geometry result, then pushing. Follow the
repository dev -> commit -> main -> regular merge -> push origin main flow.
Publish the width 384 cold coarse/fine JVP setting and fresh 64-case FEM
evaluation, including the fixed initial-condition/parameter scope, tail
errors and uncertain paired gain. Online geometry is the preferred common
workflow; fixed-pool results remain historical controls. This publication
starts no new experiment and changes no production default.

Acceptance: current results/settings appear consistently in README, case
chapter and overview; selected PDF/PNG assets and numerical provenance are
tracked and verified; the exact release tree builds and all local links pass;
only the Spinodal publication is committed, preserving all other dirty work;
main is pushed and the deployed Pages content/assets are verified.

## Publication outcome

Completed: dev commit 97f7e63 was regularly merged to main as
7f45d1e8fb617519bcbd642c8489b9daa631507b and pushed to origin/main.
[GitHub Actions run 46274291686](https://github.com/NanxiiChen/nonlocal-pino/actions/runs/46274291686)
built and deployed that exact commit successfully. The clean release build
passed all 9 pages, 422 local links, rendered graph mathematics and 12 focused
tests. It includes 71 Spinodal publication/reproduction files, with six
curated figure files totaling 1,634,476 bytes under their separate 2 MiB budget.

Live overview, Spinodal and training pages returned HTTP 200 and contain the
new 64-case results. All six PNG/PDF downloads are byte-identical to the
verified source assets. The canonical
[Spinodal section](https://nanxiichen.github.io/nonlocal-pino/spinodal.html#independent-fem-generalization)
shows the 4.6871% mean, 11.9636% worst, 44/64 below 5% and uncertain paired gain.
The [deployment receipt](../../../artifacts/spinodal_online_publication_validation.json)
records URLs, source commit, checksums and exact HTTP checks.

Unrelated drafts were preserved using clean release content and a scoped
index. The 38 original tracked drafts were backed up under
`/tmp/spinodal-publication-jletwac1/before/`; overlapping files were restored
after merging, and all unrelated file hashes match their original copies.
No Git stash/reset/clean/rebase was used. No raw fields, weights, fonts,
Python caches or unrelated-case drafts were committed.

No blocker or job remains. The documentation-only follow-up records this
verified deployment and closes the task using the same dev/main workflow.
It changes no website content relative to the verified deployed commit.

## Fixed evidence

Current model: width 384, seed 42, fresh SOAP, JVP, rolling 1024 slots with
32 replacements per 100 updates; 20k updates at delta 0.032 / h 0.024, then
14k at delta 0.016 / h 0.012. Training took 5 h 58 min. Fresh FEM64 mean is
4.6871%, median 4.1328%, P95 9.0438%, worst 11.9636%; 44/64 fall below 5%.
The mean 95% interval is 4.1927–5.2217%. The historical fixed-pool mean is
5.0250%; paired gain is 0.3379 percentage points, with 95% interval −0.0393
to +0.7257; 34 cases improve and 30 worsen. All 64 are outside training and
native selection. References required 204 independent FEM integrations,
6 spatial refinements and 2 h 7 min 30 s. Numerical, physical, raw-array and
figure checks passed.

Raw figures/data: `reports/spinodal-unseen64-fem-20261129/`.
Primary/paired artifacts and archived online/FEM tasks are present locally.
Weights, raw fields and environment/font binaries remain outside Git.

## /task-end

README overview and Spinodal current recipe/results, website overview/case/
training chapters, three shared figure pairs, full numerical publication
manifest, required research reproduction tools and focused tests are
committed. Historical native-eight and 50k results remain labeled separately.
Production training defaults and other cases are unchanged.

Validation: 12 focused tests passed in the clean release tree; 9 pages and
422 local links passed; all 64 statistics and byte hashes are checked at
build time; Pages build/deploy succeeded; 9 live HTTP checks and six exact
asset hashes passed. Final scope/draft-preservation checks and
`git diff --check` passed. The active task is cleared.
Memory files: docs/PROGRESS.md, docs/DECISIONS.md and this archived task.
