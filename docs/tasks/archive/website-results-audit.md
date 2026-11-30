# Website results audit and publication

The Spinodal chapter and overview now feature the rolling PINO on 64 new FEM geometries (4.6871% mean, 44/64 below 5%, worst 11.9636%). They link the original eight-case tables and figures at their archived revision. The six matched direct solves show how the calibrated graph reduced mean error from 31.73% to 2.07%.

| Case | Website evidence checked |
| --- | --- |
| Spinodal | Current independent FEM64 scores, direct six-case comparison, removal of the two obsolete table headings and figure references. |
| Electropolish | JVP/BDF2 on 64 local-FD profiles, optimized 15k FiLM and joint-query architecture runs, five fixed libraries and continuous sampling. |
| Ice melting | Six 10k time-derivative endpoints on 64 native-reference ellipsoids, selected recipe and its eight-shape benchmark, separate local CG2 check. |
| Ceramic corrosion | Four fixed libraries and two 20k rolling controls, seed-44 continuation to 30k and device repeat, optimized causal FiLM/joint controls and independent local-FEM accuracy. |
| Two-phase channel | Original 20k results on three geometries, 12 means checked against individual fields, 9.16 h trainer clock and about 9.18 h complete process interval. |

## Verification

The clean dev tree built all nine pages. The five focused metric and library tests passed. All 423 relative links and 33 linked main-branch repository paths resolved. Website sources and their data, images and figure support were committed on dev at e69d071, merged to main as 3329dca and pushed. [Pages run 46362600781](https://github.com/NanxiiChen/nonlocal-pino/actions/runs/46362600781) built and deployed that commit.

All nine live pages and all 62 displayed PNG/PDF files matched the clean build. Both canonical overview and Spinodal URLs returned HTTP 200 with the revised content. The obsolete 31.9216% table and its convergence and distribution figures have no references in the public page bodies. The historical record is linked and the prior bookmark leads to the direct-solver comparison. [HTTP and hash receipt](../../../artifacts/website_results_publication_20261130.json).

Completed. No blocker or outstanding action. The final documentation-only commit records the verification. The affected memory files are PROGRESS.md, DECISIONS.md and this archive.
