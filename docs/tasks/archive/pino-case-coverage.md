# Paired field galleries for the five main cases

Verify an evolution figure for the actual best, lower-middle and worst
sample in each principal case, and a second figure that covers multiple
identified samples. Use the same model and reference for each pairing.
Expose both in the individual README and website chapter, with sample IDs,
cohort size, ranking convention and times. Verify the files and built site.

Completed on 2026-12-01 in the local checkout. The
[figure index](../../../assets/pino-case-coverage/README.md) records the ten
exports, the data and reproduction commands. Each of the five case READMEs
and website chapters embeds its pair consecutively. The repository and
website overviews link to the paired displays. Historical figures keep their
original selections and references.

| Case | Best / middle / worst IDs | Companion coverage |
|---|---|---|
| Ice melting | 52 / 33 / 56 | Full-volume phase error for all 64 ellipsoids |
| Electropolish | 30 / 5 / 56 | Phase error for all 64 profiles against local FD101 |
| Confined Spinodal | 2000060 / 2000031 / 2000055 | Independent FEM phase error for all 64 unseen draws |
| Two-phase flow | 1 / 2 / 0 | Every saved time for all three reserved channels (39 observations) |
| Ceramic-particle corrosion | 50 / 40 / 30 | 24 geometry-stratified terminal fronts and full 64-case error plot |

Rebuilt Spinodal's space-time figure from the rolling 34k held-out FEM
study and Ceramic's from the three-method 20k comparison's saved Nonlocal
fields. This aligns the checkpoint, test IDs and reference across both plots
for each case. The earlier eight-geometry Spinodal and different 20k Ceramic
checkpoint remain documented separately. The other three evolution figures
retain their original exports. Four small scripts render the new plots and
verify the saved inputs. The Ceramic renderer reuses the historical gallery
implementation with an explicit checkpoint specification.

Verification completed on the archived fields. The Melting and Electropolish
replays checked 128 space-time scores and 30 displayed snapshot scores.
Spinodal checked 64 prediction hashes, stored times, points, FEM fields and
pooled scores. Channel checked all 39 frame measurements against the same
20k prediction bank, including all 15 displayed values. Ceramic checked
64 pooled scores against the published CSV and all 24 stratified IDs and
their order against the terminal-front PDF. An independent review inspected
all ten PDFs and PNGs and verified editable text and embedded fonts.

`npm --prefix website run build` produced nine pages. The five pages and five
example READMEs passed checks for adjacent figure order. All overview anchors,
ten PNG dimensions, ten corresponding PDF downloads and the 20 published
files under `assets/case-coverage` matched their source paths or bytes.
The five touched Python modules compiled and `git diff --check` passed.
No outstanding figure work. The local website build is in `website/dist/`.
