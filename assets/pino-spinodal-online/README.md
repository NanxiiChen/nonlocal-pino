# Online Spinodal FEM64 publication

These three verified PDF/PNG pairs are shared by the example README and website:

- `confined_ch2d_online_fields`: FEM/PINO/signed errors for the best, lower
  middle and worst of all64 new FEM geometries, at physical time3.
- `confined_ch2d_online_comparison`: all64 paired errors for the frozen
  fixed-pool and rolling coarse/fine cold checkpoints.
- `confined_ch2d_online_native_convergence`: two native progress monitors,
  with a separate measured elapsed-time clock for each training stage.

The separate collection budget is2MiB, with1MiBper file. The six files total
1,634,476bytes. Historical main figures and their budgets remain unchanged.
[Publication record](../../artifacts/spinodal_online_publication.json) stores
the exact source paths, hashes, configuration, cohort, metrics and font audits.

Regenerate from the already verified external fields/figures without training:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/publish_spinodal_online.py \
 --study reports/spinodal-unseen64-fem-20261129 \
 --training reports/spinodal-online-cold-jvp-20261129 \
 --assets assets/pino-spinodal-online --output artifacts/spinodal_online_publication.json
```

The64-case current-model mean is4.6871%,P95 9.0438%,worst11.9636%,44/64below5%.
The paired mean gain is uncertain, and the all-case5%target remains unmet.
Field ranking and display time do not select a checkpoint or alter statistics.
