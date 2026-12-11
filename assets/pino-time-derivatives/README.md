# Melting time-derivative figures

The [current Melting PDF](icemelting3d_time_derivatives_fd.pdf) scores
the six final checkpoints against 64 independent local FD references and uses
the original recorded cold times. [PNG](icemelting3d_time_derivatives_fd.png) ·
[Per-case data and figure manifests](../../artifacts/melting_fd_ablation_figures.json).

```bash
.venv/bin/python -m scripts.render_melting_fd_ablations --output NEW_DIRECTORY
```

[Archived direct-reference metrics and timings](../../artifacts/melting_time_derivative_results.json).
