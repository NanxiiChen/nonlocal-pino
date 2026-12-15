# Training input library figures

## Electropolishing and Ice melting

The [paired figure](electro_ice_budget.png) uses the original final
checkpoints after 15,000 and 10,000 updates, respectively, with seed 42.
For each fixed library, average its 64 local FD test errors first. Each
blue point then takes the lowest of those means up to that size. Online
sampling is a separate reference. The two panels use independent log scales.

The [CSV](electro_ice_library_scores.csv) reports raw relative L² errors
for each input at each exact size and for online sampling. Electropolishing
averages phase and concentration errors per profile. Ice melting pools
phase errors over five frames per ellipsoid. The winning sizes at
32/64/128/256/512 are 32/64/128/256/512 for Electropolishing and
32/32/128/128/128 for Ice melting. This retrospective summary does not
establish a monotone effect of increasing library size.

[Editable PDF](electro_ice_budget.pdf) · [Reproduction](../../website/README.md#training-library-comparison).

## Individual studies

| Study | Fixed library | Rolling or continuous control | Figure and data |
| --- | --- | --- | --- |
| Electropolish, 15k updates, 64 local-FD test profiles | 32, 64, 128, 256 and 512 initial profiles | Fresh profiles throughout training, 1.5335% mean error | [PNG](electropolish2d_library_size_error.png) · [PDF](electropolish2d_library_size_error.pdf) · [Data](../../artifacts/electropolish_library15k_results.json) |
| Ceramic corrosion, 20k updates, 64 local-FEM test geometries | 32, 64, 128 and 256 geometries | Rolling geometries, 3.9539% (seed 42) and 4.0182% (seed 44) | [PNG](particle_corrosion2d_library_size_error.png) · [PDF](particle_corrosion2d_library_size_error.pdf) · [Data](../../artifacts/ceramic_library20k_results.json) |

Each test input contributes the mean of its phase and concentration errors.
Shading shows one sample standard deviation across the 64 inputs. The Ceramic
rolling repeat also changed GPU, so the difference includes both seed and
device effects. Each PDF/PNG pair has a 256 KiB combined budget and a 192 KiB
per-file limit. The 85 × 62 mm Ceramic figure uses editable embedded Helvetica,
NPG colors and automatic log limits. Raw fields, fonts and checkpoints stay
in the external study bundles.

The earlier combined Electropolish 10k and Ceramic 20k figure is kept with
its [historical results](../../artifacts/fixed_condition_library_results.json).
