# README synchronization with the published technical report

The landing page, all five case READMEs and two figure indexes were checked against the deployed website. Spinodal's obsolete eight-case, 50k FEM tables and plots now live at the same immutable revision linked by the website. The landing page and case README give the mean phase error of 4.6871% on 64 independent FEM geometries (44 below 5%, worst 11.9636%). The direct integration comparison uses six matched geometries and records the change from 31.73% to 2.07%.

The Electropolish and Melting READMEs now include the six JVP/BDF2 controls on 64 local-FD and native nonlocal cases, respectively. The Ceramic chapter reports the accepted fixed and rolling library, architecture and budget studies. The Channel chapter distinguishes the 9.16 h trainer clock from the approximately 9.18 h elapsed process time. The figure indexes identify the corresponding published results.

## Verification

The checked dev content was committed at 27e4575, regularly merged to main at 5aa4185 and pushed. A check of all local links in the landing page and figure indexes, plus newly referenced local paths and headings in the case READMEs, passed 145 checks. The updated repository and website links, historical targets and reported numbers were checked against the release, and git diff --check passed.

The GitHub contents API returned the expected Git blob for each of the eight READMEs at main. GitHub's rendered HTML contained the expected results and historical link, and neither the old figure filenames nor the old score appeared in the landing page or case README. At the pinned revision the anchored section, 31.9216% result and both historical plots were verified. The [Pages run](https://github.com/NanxiiChen/nonlocal-pino/actions/runs/46363947866) triggered by the figure index also succeeded.

[Published README commit](https://github.com/NanxiiChen/nonlocal-pino/commit/5aa418598d381830d5bd67cfe4cc9ce10dcafbcb) · [Archived Spinodal comparison](https://github.com/NanxiiChen/nonlocal-pino/blob/7f45d1e8fb617519bcbd642c8489b9daa631507b/examples/confined_ch2d/README.md#spatial-method-accuracy-and-cost).

Completed. No blocker or next action. Memory updated in PROGRESS.md, DECISIONS.md and this archive.
