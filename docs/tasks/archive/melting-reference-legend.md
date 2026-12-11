# Ice melting main legend and JVP baseline

## Goal

Use the requested `reference interface` wording in the active Melting
main figure. Clarify which frozen model each of the two reported JVP
errors describes. Preserve the data and selection of both figures.

## Results and verification

The main plot now reads `reference interface`. The source, editable PDF,
PNG and local technical report are synchronized. The PNG diff is confined
to the legend text (917, 880)–(1125, 900). The PDF retains the same
physical dimensions, image and vector path counts, and embedded fonts.
The label and numeric data for both figures were verified.

The plotted JVP checkpoint is the seed-42 time-derivative study's 10k
endpoint, with raw pooled FD ratio 0.0010664896 (0.10664896%).
The selected main figure uses the seed-43 rolling 10k checkpoint,
which gives 0.0022439338 (0.22439338%). Both use all 64 local FD references
and the same five-time volume error. The user kept the JVP caption as written.

[Gallery provenance](../../../artifacts/melting_fd_gallery.json) ·
[Paired FD evaluations](../../../artifacts/melting_ablation_fd_evaluation.json).
