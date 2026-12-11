# Cross-case phase violin layout

## Goal

Compact the cross-case violin canvas with fixed existing font sizes.
Drop the repeated sample count under each case, and display Spinodal
and Two-phase flow. Regenerate both variants and the local report preview.

## Results and verification

Complete. Updated the shared rendering script and both the current natural
channel and older channel exports. The new PDF canvas is 135 × 68 mm
(previously 150 × 75 mm) and both previews are 1594 × 803 px. Axis text is
still 6–7 pt in embedded Helvetica. The bottom labels read Ice melting,
Electropolish, Spinodal, Two-phase flow and Ceramic corrosion. Sample
counts remain available in the statistical data.

Verified each candidate's label spacing and page bounds. Both 320-row CSV
files are byte-identical to their respective prior versions, and the
quartiles and KDE statistics match exactly. Synchronized dimensions,
checksums and the local preview. The report builds all nine pages, and
the local links, image copies and embedded fonts checks passed.
`git diff --check` passed. No pending action.

[Current figure PDF](../../../assets/channel-natural64/phase-error-violins.pdf) ·
[Renderer](../../../scripts/render_case_phase_violins.py).
