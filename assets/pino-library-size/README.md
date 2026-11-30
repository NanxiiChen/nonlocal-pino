# Training input library figures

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
