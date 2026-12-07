# Synchronize the channel comparison figures

The website already used the natural scalar no-flux run for both the convergence and held-out distributions. Updated the example and root READMEs, comparison guide, figure indexes and cross-case violin links to use the same figures. Earlier explicit-Neumann results are labeled as historical controls. No training or reference solves were needed.

Checked all 492 plotted development errors against the three original training logs (41 checkpoints × 3 methods × 4 fields) and all 768 final errors against the frozen evaluation records (64 geometries × 3 methods × 4 fields). The two plots' PNG, PDF and CSV downloads match the source asset hashes and the local site byte for byte. The nine-page site build and the documentation links passed verification. This revision is local.

[Figure provenance](../../../assets/channel-natural64/comparison-figures.json) · [Comparison section](../../../examples/channel_nsch2d/README.md#three-method-accuracy-and-cost).
