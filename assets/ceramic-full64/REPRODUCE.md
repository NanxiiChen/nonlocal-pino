# Reproduce the Ceramic 64-case figures

Run from the repository root on the study server. Figure 2 takes the
fixed-256 checkpoint and scores from the Ceramic corrosion row of
[`artifacts/pino_best_nonlocal_table_main.json`](../../artifacts/pino_best_nonlocal_table_main.json).
The row's `gallery.source_receipt` points to the archived ranked figure
and its prediction and reference paths. Figures 1 and 3, the atlas and
`case_errors.csv` use the original three final 20k checkpoints in
`artifacts/ceramic_component_comparison_figures.json`. The original
[source index](field_index.json) gives the independent FEM and all three
prediction paths per ID, checkpoint hashes, geometry records and time grid.
The study used Python 3.12.3, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.0
and PyMuPDF 1.26.7. The plot checks use the server's embedded-font Helvetica
TTF, Poppler and PDF audit environment. All computation uses CPU.

The [server file record](large-outputs.json) identifies the original atlas and delivery ZIP by path and SHA-256. The delivery ZIP contains the earlier spacing-group figure, tables and check records at its root.
Its `source/` directory follows the repository layout and contains the scripts
for this study, including the wall reconstruction helper. When reproducing in
a new checkout, use those files with the original repository and its archived
FEM, model and wall inputs. The repository base used for this package was
`680dfc3a215c`. Run `sha256sum -c SHA256SUMS` in the extracted package to
check the delivered files.

```bash
cd /root/nonlocal-pinn
set -euo pipefail
py=.venv/bin/python
out=reports/ceramic-full64-replay
pub=artifacts/ceramic_component_comparison_figures.json
ranked=artifacts/pino_best_nonlocal_table_main.json
font=/root/.local/share/fonts/pino/Helvetica.ttf
wall=reports/paper-wall-flux-20261130/ceramic
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH=.:src:scripts:/tmp/pino-pdf-audit
export JAX_PLATFORMS=cpu

"$py" -m scripts.ceramic_full64_fields --output "$out"
"$py" -m scripts.ceramic_full64_errors --output "$out"
"$py" -m scripts.ceramic_full64_fronts draw --publication "$ranked" --output "$out" --font "$font"
"$py" -m scripts.ceramic_full64_front_check --output "$out"
"$py" -m scripts.ceramic_full64_flux --manifest "$pub" --wall-archive "$wall" --output "$out"
"$py" -m scripts.ceramic_full64_flux_plot --output "$out"
"$py" -m scripts.ceramic_full64_atlas --index "$out/field_index.json" --out "$out" --font "$font"
"$py" -m scripts.ceramic_full64_atlas --index "$out/field_index.json" --out "$out" --font "$font" --audit-pdf
"$py" -m scripts.ceramic_full64_paper --output "$out" --font "$font"
"$py" -m scripts.ceramic_full64_audit --output "$out"
"$py" -m scripts.ceramic_full64_atlas_check --index "$out/field_index.json" \
  --pdf "$out/ceramic-fields-64.pdf" --output "$out/atlas-field-check.json"
```

**Numerical inputs.** The reference bundle contains 64 locally solved,
boundary-fitted P1 geometries. Its `case_NNN.npz` files contain the triangles,
coordinates and physical solution. All 192 original predictions and all 64
predictions from the fixed-256 checkpoint were already present.
The field error CSV uses fractions multiplied by 100 and gives the underlying
sums of squares. The atlas uses linear interpolation inside the original
material triangles and masks the particle interiors. Field alignment,
random sampling and page coverage have their own CSV receipts.

**Figure 2.** For the companion alone run the `ceramic_full64_fronts draw`
and `ceramic_full64_front_check` commands above. The renderer draws from all
64 test IDs with `np.random.default_rng(42).choice(np.arange(64), size=24, replace=False)`.
The [sample table](front_samples.csv) records the draw order and each
350 s relative L² error as a ratio. Each error pools the squared phase
differences and the squared FEM phase over all original fitted nodes,
then takes the square root of their ratio. The renderer validates the
checkpoint hash, main figure exports and selected 350 s scores, then
uses the ranked figure's palette on the original fitted triangles.
The [archived spacing groups](front_selection.csv)
and [selection receipt](front_selection.json) belong to the earlier delivery ZIP.

**Wall reconstruction.** The existing wall archive contains all 64 cases.
The flux command rebuilds the one-sided stencils on every native mesh, checks
the normals with coordinate fields and compares all particle flux samples
at 0.3, 0.4 and 0.5 µm support with the archived signed arrays. It also checks
the nominal RMS against the original geometry-level table. Reconstructing the
historical wall archive itself uses the following three commands with a fresh archive directory and the environment above.

```bash
wall=reports/ceramic-wall-replay
"$py" -m docs.tasks.paper_ceramic_wall pilot --out "$wall"
"$py" -m docs.tasks.paper_ceramic_wall full --out "$wall"
"$py" -m docs.tasks.paper_ceramic_summary --out "$wall"
```

**Data dictionary.** `nonlocal_replay`, `fem_weak` and `local_ad` are the original
Nonlocal PINO, FEM-PINO and Local AD keys. `local_FEM` is the independent numerical
reference. The per-ID flux values in the CSV have units of µm/s for normalized
concentration. Multiplying by 1,000 gives the nm/s axis in Figure 3.

**Export verification.** The [end-to-end check](acceptance.json) independently
recomputes 384 original comparison errors and the featured model's 64
pooled and 64 terminal phase errors, re-applies the selection rule
and checks all three captions, wall rows and atlas page labels. The
[companion check](front_validation.json) checks the random draw, embedded
field colors, FEM contours, particle masks and editable text.
The [rendered-field check](atlas-field-check.json) samples material points in
all 896 actual PDF panels, reconstructs their P1 values from the original
fields, and verifies the embedded colours and composited page orientation.
