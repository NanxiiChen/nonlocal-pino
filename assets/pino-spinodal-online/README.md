# Online Spinodal FEM64 publication

These three verified PDF/PNG pairs are shared by the example README and website:

- `confined_ch2d_online_fields`: FEM/PINO/signed errors for the best, lower
  middle and worst of 64 new FEM geometries at time 3. The two phase
  columns share a scale from −1 to 1. On the PINO panels, dashes trace
  the FEM zero contour reconstructed on the original triangles. The
  signed difference uses the original centroid fields and its own ±0.2 scale.
- `confined_ch2d_online_comparison`: all64 paired errors for the frozen
  fixed-pool and rolling coarse/fine cold checkpoints.
- `confined_ch2d_online_native_convergence`: two native progress monitors,
  with a separate measured elapsed-time clock for each training stage.

The separate collection budget is2MiB, with1MiBper file. The six files total
1,278,273 bytes. Historical main figures and their budgets remain unchanged.
[Publication record](../../artifacts/spinodal_online_publication.json) stores
the exact source paths, hashes, configuration, cohort, metrics and font audits.

Regenerate from the verified external fields on the study server. Use a new
output directory for each rendering run. The publication record points to
the directory used for the current figures.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:scripts:/tmp/pino-pdf-audit
export LD_LIBRARY_PATH=/tmp/pino-poppler-audit/usr/lib/x86_64-linux-gnu
fields=reports/companion-phase-galleries/spinodal-comparison-$(date -u +%Y%m%d-%H%M%S)
mkdir -p "$(dirname "$fields")"
.venv/bin/python -m docs.tasks.spinodal_unseen64_plot \
 --study reports/spinodal-unseen64-fem-20261129 --output "$fields" \
 --font /root/.local/share/fonts/pino/Helvetica.ttf \
 --pdffonts /tmp/pino-poppler-audit/usr/bin/pdffonts
.venv/bin/python scripts/publish_spinodal_online.py --field-figures "$fields" \
 --study reports/spinodal-unseen64-fem-20261129 \
 --training reports/spinodal-online-cold-jvp-20261129 \
 --assets assets/pino-spinodal-online --output artifacts/spinodal_online_publication.json
```

The64-case current-model mean is4.6871%,P95 9.0438%,worst11.9636%,44/64below5%.
The paired mean gain is uncertain, and the all-case5%target remains unmet.
Field ranking and display time do not select a checkpoint or alter statistics.
