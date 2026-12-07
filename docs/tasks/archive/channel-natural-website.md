# Natural scalar no-flux channel website update

## Goal and acceptance

Use the matched 20k natural scalar closure as the report's primary channel model. Align the homepage, case chapter, framework statements, supporting comparisons and figures with the 64-case FEM audit. Show the explicit-Neumann control, the velocity and pressure tradeoff, and the different meanings of discrete and continuous wall flux. Rebuild and verify the local report and downloads. Preserve historical records and training configurations.

## Outcome

Completed the local website revision. The [channel chapter](../../../website/content/two-phase-flow.md), overview, training and spatial-method chapters identify the natural closure and its limits. The explicit control retains its own results, configuration and timing. Other case chapters link to the updated shared distribution. The five new figures and the matched audit downloads live in [channel-natural64](../../../assets/channel-natural64/). The build and deployment path filters include the new files.

The frozen natural model's full-trajectory and final phase errors on 64 FEM channels average 1.6717% and 1.9463%. The original explicit model averages 1.7173% over the trajectory. Its velocity errors are smaller on all 64 channels and its pressure errors are smaller on 55. The new reports describe the discrete wall exchange separately from the measured derivative of the continuous neural field.

## Verification and release state

- The ranked fields, 24 preselected mid-passage fields, three-method development curves, 64-case three-method distribution and five-case phase distribution all use the same new channel checkpoint. The field plots were checked against the 39 corresponding FEM contour panels and the 64 geometry-level phase scores.
- The [build check](../../../website/channel-natural-publication.mjs) compares the published scores, ranks, manifests and checksums against the natural and historical records. Injecting an explicit score into the natural distribution or changing an unaffected violin observation triggered verification failures. All 19 downloads passed on the original data.
- `npm --prefix website run build` produced nine pages. A local Chromium check opened each one, decoded the images, resolved 505 local resource links and anchors, and compared the 24 channel table cells and homepage phase metrics with the published records. At a 390 px viewport the channel page fit without horizontal overflow.
- The update is built locally. Publication to main is pending a release request.
