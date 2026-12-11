"""Recover full 128³ solid-volume histories from the frozen PINO and reference, or draw from CSV."""
import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from scripts.render_melting_electropolish_errors import digest

ROOT = Path(__file__).resolve().parents[1]
NAME = "icemelting3d-solid-fraction"
N = 128
TIMES = np.linspace(0, 1, 5)
SECONDS = TIMES * 5


def read(path):
    return json.loads(Path(path).read_text())


def frozen_predictor(spec):
    import equinox as eqx
    import jax
    from ml_collections import ConfigDict
    from examples.icemelting3d.operator_data import build_network

    if jax.default_backend() != "gpu":
        raise RuntimeError("Recomputing the archived model requires its validated GPU inference backend")
    c = ConfigDict(read(spec["config"]))
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", c.train.matmul_precision)
    model = eqx.tree_deserialise_leaves(spec["checkpoint"], build_network(c, jax.random.key(0)))
    source = Path(spec["checkpoint"]).parent / "source/examples/icemelting3d/operator_training.py"
    module = importlib.util.spec_from_file_location("frozen_melting_operator", source)
    frozen = importlib.util.module_from_spec(module)
    module.loader.exec_module(frozen)
    predict = frozen.make_predictor(c)
    return lambda parameters, xyz: predict(model, parameters, xyz, TIMES), {
        "device": jax.devices()[0].device_kind, "frozen_code": str(source), "frozen_code_sha256": digest(source)}


def collect(base):
    start = time.monotonic()
    proof = read(ROOT / "assets/pino-case-coverage/icemelting3d-phase-errors.json")
    source_path = Path(proof["source_figure"])
    if digest(source_path) != proof["source_figure_sha256"]:
        raise ValueError("Ranked gallery source changed")
    archive = read(source_path)
    spec = read(archive["original_spec"])
    cfg = read(spec["config"])
    if (spec["checkpoint"] != proof["checkpoint"] or digest(spec["checkpoint"]) != proof["checkpoint_sha256"]
            or cfg["train"]["seed"] != spec["runtime_seed"] or cfg["train"]["iterations"] != spec["checkpoint_step"]
            or spec["physical_time_scale_seconds"] != 5 or spec["surface_axis_points"] != N):
        raise ValueError("Unexpected model, physical time scale or native grid")
    records = sorted(archive["records"], key=lambda row: row["index"])
    manifest_path = Path(records[0]["reference"]).parent / "manifest.json"
    manifest = read(manifest_path)
    ids = [row["index"] for row in records]
    if ids != list(range(2, 66)) or ids != manifest["test_indices"] or manifest["identity"]["grid"] != [N]*3:
        raise ValueError("Unexpected case IDs or reference grid")
    known_dense = {row["index"] for row in archive["selected"]}
    fd = "FD128" in proof["numerical_reference"]
    reference_prefix = "fd" if fd else "direct"
    field_root = Path(archive["field_archive"]) if fd else source_path.parent
    axis = np.linspace(0, 1, N, dtype=np.float32)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    idx = np.rint(np.linspace(0, N-1, 24)).astype(int)
    flattened = np.ravel_multi_index(np.meshgrid(idx, idx, idx, indexing="ij"), (N, N, N)).ravel()
    predict, backend = frozen_predictor(spec)
    rows, max_replay, inputs = [], 0., []
    for rec in records:
        i = rec["index"]
        entry = {k: rec[k] for k in ("index", "reference", "prediction")}
        with np.load(rec["reference"]) as ref, np.load(rec["prediction"]) as saved:
            np.testing.assert_array_equal(saved["points"], ref["points"])
            np.testing.assert_array_equal(points[flattened], saved["points"].astype(np.float32))
            np.testing.assert_array_equal(saved["parameters"], manifest["parameters"][i])
            np.testing.assert_array_equal(ref["parameters"], saved["parameters"])
            np.testing.assert_array_equal(TIMES, ref["time"])
            np.testing.assert_array_equal(TIMES, saved["time"])
            if i in known_dense:
                cached_path = field_root / f"melting_dense_{i:03d}.npz"
                with np.load(cached_path) as cached:
                    np.testing.assert_array_equal(cached["axis"], axis)
                    np.testing.assert_array_equal(cached["time"], TIMES)
                    dense = cached["phi"].reshape(5, -1)
                entry["archived_dense_prediction"] = str(cached_path)
            else:
                dense = predict(saved["parameters"], points)
            if (dense.shape != (5, N**3) or not np.isfinite(dense).all()
                    or np.min(dense) < -1 or np.max(dense) > 1):
                raise ValueError(f"Invalid physical phase at ID {i}")
            replay = float(np.abs(dense[:, flattened] - saved["prediction"]).max())
            if replay > spec["replay_tolerance"]:
                raise ValueError(f"GPU prediction differs from original diagnostic grid at ID {i}: {replay}")
            max_replay = max(max_replay, replay)
            count = np.count_nonzero(dense > 0, axis=1)
            direct = ref["positive_fraction"] * N**3
            sampled_direct = np.count_nonzero(ref["phi"] > 0, axis=1)
            sampled_pino = np.count_nonzero(saved["prediction"] > 0, axis=1)
            if (direct.shape != (5,) or not np.isfinite(direct).all() or (np.rint(direct) != direct).any()
                    or (direct < 0).any() or (direct > N**3).any()
                    or (sampled_direct > direct).any()):
                raise ValueError(f"Invalid 128³ reference occupancy at ID {i}")
            for k, t in enumerate(SECONDS):
                rows.append(dict(sample_id=i, time_s=t, nodes=N**3, pino_positive_nodes=int(count[k]),
                                 pino_solid_fraction=count[k]/N**3, diagnostic_nodes=24**3,
                                 pino_diagnostic_positive_nodes=int(sampled_pino[k]),
                                 **{reference_prefix+"_positive_nodes": int(direct[k]),
                                    reference_prefix+"_solid_fraction": direct[k]/N**3,
                                    reference_prefix+"_diagnostic_positive_nodes": int(sampled_direct[k])}))
            inputs.append(entry)
        print(f"ID {i:02d} verified at five times ({time.monotonic()-start:.1f} s)", flush=True)

    with base.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(definition="Equal-node volume fraction count(phi > 0) / 128³ on both full native cubes.",
                  reference=proof["numerical_reference"],
                  reference_code=f"examples/icemelting3d/{'fd_reference' if fd else 'operator_reference'}.py",
                  manifest=str(manifest_path),
                  source_figure=str(source_path), checkpoint=spec["checkpoint"], checkpoint_sha256=proof["checkpoint_sha256"],
                  config=spec["config"], seed=spec["runtime_seed"], step=spec["checkpoint_step"],
                  archived_full_field_ids=sorted(known_dense), new_forward_only_ids=sorted(set(ids)-known_dense),
                  scope="64 held-out geometries, five saved snapshots, full x/y/z nodes including the cube faces",
                  replay_count=len(ids), max_diagnostic_grid_replay_abs_phi=max_replay,
                  replay_tolerance=spec["replay_tolerance"], reference_resolution_quantum=1/N**3,
                  runtime_seconds=time.monotonic()-start, backend=backend, inputs=inputs,
                  redraw="env PYTHONPATH=/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_melting_solid_fraction --assets assets/pino-case-coverage",
                  recompute="env OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.:src:/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_melting_solid_fraction --assets assets/pino-case-coverage --recompute")
    base.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


def draw(base):
    import fitz
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from docs.tasks.ceramic_fem_comparison_figures import FONT, style

    with base.with_suffix(".csv").open() as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 320:
        raise ValueError("Expected 64 test IDs and exactly five observations per geometry")
    ids = np.array([int(row["sample_id"]) for row in rows]).reshape(64, 5)
    times = np.array([float(row["time_s"]) for row in rows]).reshape(64, 5)
    np.testing.assert_array_equal(ids, np.tile(np.arange(2, 66)[:, None], (1, 5)))
    np.testing.assert_array_equal(times, np.tile(SECONDS, (64, 1)))
    fractions = {}
    coarse = {}
    reference_prefix = "fd" if "fd_solid_fraction" in rows[0] else "direct"
    reference_name = "FD" if reference_prefix == "fd" else "Direct"
    for prefix in ("pino", reference_prefix):
        values = np.array([float(row[prefix+"_solid_fraction"]) for row in rows]).reshape(64, 5)
        cubes = np.array([int(row["nodes"]) for row in rows]).reshape(64, 5)
        dense_count = np.array([int(row[prefix+"_positive_nodes"]) for row in rows]).reshape(64, 5)
        coarse_count = np.array([int(row[prefix+"_diagnostic_positive_nodes"]) for row in rows]).reshape(64, 5)
        if (np.any(cubes != N**3) or np.any(dense_count < coarse_count) or np.any(dense_count > cubes)
                or np.any(coarse_count < 0) or np.any(coarse_count > 24**3)
                or any(int(row["diagnostic_nodes"]) != 24**3 for row in rows)):
            raise ValueError("Invalid full-grid or diagnostic positive node count")
        np.testing.assert_array_equal(values, dense_count / cubes)
        fractions[prefix] = 100 * values
        coarse[prefix] = 100 * coarse_count / 24**3

    pino = fractions["pino"]
    reference = fractions[reference_prefix]
    diff = pino - reference
    with mpl.rc_context(style()):
        fig, (volume, difference) = plt.subplots(1, 2, figsize=(170/25.4, 73/25.4),
                                               gridspec_kw={"width_ratios": [1.09, 1]})
        red, black, blue = "#E64B35", "#333333", "#3C5488"
        for predicted, native, delta in zip(pino, reference, diff, strict=True):
            volume.plot(SECONDS, predicted, color=red, alpha=.20, lw=.4)
            volume.plot(SECONDS, native, color=black, alpha=.23, lw=.34, dashes=(2, 1.8))
            difference.plot(SECONDS, delta, color=blue, alpha=.20, lw=.45)
        volume.plot(SECONDS, np.median(pino, axis=0), color=red, marker="o", ms=3,
                    mfc="white", mew=.65, lw=1.15, label="PINO median")
        volume.plot(SECONDS, np.median(reference, axis=0), color=black, dashes=(3, 2),
                    marker="+", ms=2.8, mew=.6, lw=.8, label=f"{reference_name} median")
        difference.axhline(0, color="#555555", ls=":", lw=.65, zorder=0)
        difference.plot(SECONDS, np.median(diff, axis=0), color=blue, marker="o",
                        ms=2.6, lw=1.05, label="Paired median")
        volume.set(title="(a)  Solid volume", ylabel="Solid volume fraction (%)")
        difference.set(title="(b)  Paired difference", ylabel=f"PINO − {reference_name} (percentage points)")
        for panel in (volume, difference):
            panel.set(xlabel="Physical time (s)", xticks=SECONDS, xticklabels=["0", "1.25", "2.5", "3.75", "5"])
            panel.spines[["top", "right"]].set_visible(False)
            panel.title.set_size(7)
            panel.margins(x=.028, y=.07)
            panel.yaxis.set_major_locator(MaxNLocator(nbins=4))
        volume.legend(loc="upper right", handlelength=2.8)
        difference.legend(loc="upper left", handlelength=2.3)
        fig.subplots_adjust(left=.088, right=.985, bottom=.183, top=.90, wspace=.34)
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    with fitz.open(base.with_suffix(".pdf")) as doc:
        page = doc[0]
        if (page.get_image_info() or not all(page.search_for(s) for s in ("Solid volume", "Paired difference",
                "Physical time (s)", f"{reference_name} median", "Paired median")) or len(page.get_drawings()) < 3*64):
            raise ValueError("Missing editable curve families, labels or vector objects")
        for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
            for line in block["lines"]:
                for span in line["spans"]:
                    if ("Helvetica" not in span["font"] or not 4.99 <= span["size"] <= 7.01
                            or not page.rect.contains(fitz.Rect(span["bbox"]))):
                        raise ValueError("Font or page bounds failed PDF audit")
        for xref, _, _, name, *_ in page.get_fonts():
            if "Helvetica" not in name or not doc.extract_font(xref)[3]:
                raise ValueError(f"Unembedded or unexpected PDF font: {name}")
    # A standalone copy of the published CSV can be redrawn without the original
    # inference receipt. Preserve that receipt whenever it accompanies the CSV.
    receipt = read(base.with_suffix(".json")) if base.with_suffix(".json").is_file() else {}
    receipt["summary"] = {
        "mean_absolute_difference_pp_all_320": float(np.mean(abs(diff))),
        "maximum_absolute_difference_pp_all_320": float(np.max(abs(diff))),
        "mean_absolute_difference_pp_at_5s": float(np.mean(abs(diff[:, -1]))),
        "terminal_positive_cases": {k: int(np.sum(a[:, -1] > 0)) for k, a in fractions.items()},
        "terminal_full_grid_pino_only_positive_ids": ids[(pino[:, -1] > 0) & (reference[:, -1] == 0), 0].tolist(),
        f"terminal_full_grid_{reference_prefix}_only_positive_ids": ids[(reference[:, -1] > 0) & (pino[:, -1] == 0), 0].tolist(),
        "comparative_max_reference_coarsening_discrepancy_pp": float(np.max(abs(reference-coarse[reference_prefix]))),
        "reference_terminal_positive_cases_missed_by_24cube": int(np.sum((reference[:, -1]>0) & (coarse[reference_prefix][:, -1]==0))),
        f"all_{reference_prefix}_trajectories_nonincreasing": bool((np.diff(reference, axis=1) <= 0).all()),
        "all_pino_trajectories_nonincreasing": bool((np.diff(pino, axis=1) <= 0).all()),
    }
    receipt["figure"] = dict(dimensions_mm=[170, 73], png_dpi=300, font=str(FONT), percent_scale=100,
                             interpolation="Straight segments connect the five saved snapshots.",
                             cohort="Each light path is one of 64 test ellipsoids. Heavy curves are pointwise medians.",
                             matplotlib=mpl.__version__, numpy=np.__version__, outputs=[str(base.with_suffix(ext))
                             for ext in (".png", ".pdf", ".csv")])
    base.with_suffix(".json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    output = args.assets / NAME
    if args.recompute:
        collect(output)
    draw(output)
