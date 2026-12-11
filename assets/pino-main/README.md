# Ranked field galleries

See the [current main and companion figures](../pino-case-coverage/README.md)
for the five case chapters. The featured local-FD Melting and Electropolish
galleries are here alongside the earlier Spinodal, Channel and Ceramic exports.

Five accepted phase galleries, each at 170 mm width with 5–7 pt embedded,
editable TrueType text. Dense field layers are rasterized; reference interfaces
and text remain vector. PDF/PNG pairs are byte-identical copies of the approved
external exports. Raw fields, meshes and weights remain external.

Each gallery shows **Best / Middle / Worst**, selected by equal-point,
phase-only relative L2 over the complete declared space-time evaluation grid.
Middle is the lower central actual sample after sorting by (error, sample ID).
Snapshot labels report instantaneous spatial phase error; for Melting they use
the complete original 3D volume, not only the displayed slice. These are not
channel-averaged metrics or averages of per-frame relative errors.

| Example | Cohort | Best / Middle / Worst IDs | Preview | Paper PDF |
|---|---:|---|---|---|
| icemelting3d | 64 shapes | 57 / 19 / 56 | [PNG](icemelting3d.png) | [PDF](icemelting3d.pdf) |
| electropolish2d | 64 profiles | 39 / 24 / 56 | [PNG](electropolish2d.png) | [PDF](electropolish2d.pdf) |
| confined_ch2d | 8 reserved geometries | 1027 / 1025 / 1026 | [PNG](confined_ch2d.png) | [PDF](confined_ch2d.pdf) |
| channel_nsch2d | 3 reserved geometries | 1 / 2 / 0 | [PNG](channel_nsch2d.png) | [PDF](channel_nsch2d.pdf) |
| particle_corrosion2d | 64 geometries | 50 / 53 / 30 | [PNG](particle_corrosion2d.png) | [PDF](particle_corrosion2d.pdf) |

Melting uses the 10,000-step continuous-JVP checkpoint against independent
local FD128. Electropolish uses the 15,000-step decoder-FiLM checkpoint with
full time JVP against independent local FD101. The earlier Spinodal gallery
uses its native nonlocal reference. The earlier Channel and Ceramic galleries
use independent local FEM, with the Channel development case excluded.

All five galleries have three sample rows and five time columns. In the
landscape Melting gallery each time pairs the 3D ice surface with its fixed
XY slice and overlays the local FD zero contour. Dense inference reproduced
the archived 24³ phase samples to within \(1.5\times10^{-6}\). The PINO
surfaces for samples 57 and 19 disappear at 5 s. [Reproduction and numerical checks](../../artifacts/pino_best_nonlocal_table_main.json).
Ceramic interiors retain warm ivory (#EFE7D9) with dark-gray (#333333) outlines.

- [Featured selection, checkpoints, scores and reproduction](../../artifacts/pino_best_nonlocal_table_main.json)
- [Earlier ranked-gallery selections and reproduction](../../artifacts/pino_ranked_main_preview.json)
- [Publication manifest: direct exports, sample IDs and byte budgets](../../artifacts/pino_main_figures.json)
- [Earlier local integration validation](../../artifacts/pino_ranked_main_publication.json)

The 2D renderer is `scripts/render_ranked_main_figures.py`. Select
`electropolish`, `ceramic`, `spinodal` or `channel` and supply the
corresponding prepared directory. The Melting preparer ranks the FD cohort
and extracts zero surfaces from the dense PINO cubes. Its explicit source
paths and arguments are in the [selected-checkpoint gallery record](../../artifacts/pino_best_nonlocal_table_main.json).

After reviewing a changed export, update the approved byte counts and provenance.
Copy the accepted source files into the shared README/website paths with:

```bash
.venv/bin/python -m scripts.publish_main_figures \
  --manifest artifacts/pino_main_figures.json
```

The website checks the same manifest and copies the same files without
rerendering. Keep one selected PDF/PNG pair per example: each file below 2 MiB,
all ten below 9 MiB. This does not expand any other figure collection's budget.
No numerical defaults change when the selected galleries are updated.
