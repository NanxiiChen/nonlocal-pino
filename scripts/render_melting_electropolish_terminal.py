"""Render terminal interfaces for 24 test IDs selected independently of error."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import style
from scripts.render_melting_electropolish_errors import digest


ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "assets/pino-case-coverage"
CASES = ("icemelting3d", "electropolish2d")
COLORS = {"PINO": "#E64B35", "reference": "#333333"}
DASHES = (0, (2.4, 2))
SELECTION = "Sort the 64 test IDs, then take zero-based ranks rint(linspace(0, 63, 24))."


def read(path):
    return json.loads(Path(path).read_text())


def source_and_selection(case):
    cohort = read(COVERAGE / f"{case}-phase-errors.json")
    source = read(cohort["source_figure"])
    spec = read(source["original_spec"])
    if (source["checkpoint"] != spec["checkpoint"] or source["checkpoint"] != cohort["checkpoint"]
            or digest(source["checkpoint"]) != cohort["checkpoint_sha256"]
            or digest(cohort["source_figure"]) != cohort["source_figure_sha256"]):
        raise ValueError(f"{case} model or cohort disagrees with published evolution figure")
    records = sorted(source["records"], key=lambda r: r["index"])
    ids = [r["index"] for r in records]
    first = 2 if case == "icemelting3d" else 0
    if ids != list(range(first, first + 64)):
        raise ValueError(f"Unexpected held-out IDs for {case}")
    positions = np.rint(np.linspace(0, 63, 24)).astype(int)
    return spec, [records[i] for i in positions], cohort


def measures(x, y, prediction, reference, level):
    if (prediction.shape != (len(y), len(x)) or reference.shape != prediction.shape
            or not np.isfinite(prediction).all() or not np.isfinite(reference).all()
            or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)):
        raise ValueError("Nonfinite fields, incompatible axes or field dimensions")
    return {
        "pino_plane_min": float(prediction.min()), "pino_plane_max": float(prediction.max()),
        "reference_plane_min": float(reference.min()), "reference_plane_max": float(reference.max()),
        "pino_plane_front": bool(prediction.min() < level < prediction.max()),
        "reference_plane_front": bool(reference.min() < level < reference.max()),
    }


def melting_predictor(spec):
    import equinox as eqx
    import jax
    from ml_collections import ConfigDict
    from examples.icemelting3d.operator_data import build_network

    if jax.default_backend() != "gpu":
        raise RuntimeError("Use the GPU backend qualified against the saved melting predictions")
    config = ConfigDict(read(spec["config"]))
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", config.train.matmul_precision)
    model = eqx.tree_deserialise_leaves(spec["checkpoint"], build_network(config, jax.random.key(0)))
    frozen_path = Path(spec["checkpoint"]).parent / "source/examples/icemelting3d/operator_training.py"
    module = importlib.util.spec_from_file_location("frozen_melting_operator", frozen_path)
    frozen = importlib.util.module_from_spec(module)
    module.loader.exec_module(frozen)
    predict = frozen.make_predictor(config)
    return lambda parameters, points, time: predict(model, parameters, points, time), {
        "device": jax.devices()[0].device_kind,
        "frozen_prediction_code": str(frozen_path),
        "frozen_prediction_code_sha256": digest(frozen_path),
    }


def melting(spec, records):
    cached = all("slice_prediction" in record for record in records)
    if cached:
        backend = {"device": "Qualified archived GPU slice replay",
                   "slice_sources": [record["slice_prediction"] for record in records]}
    else:
        predict, backend = melting_predictor(spec)
    axis = np.arange(128) / 127
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    rows, fields = [], []
    for rec in records:
        with np.load(rec["prediction"]) as old, np.load(rec["reference"]) as ref:
            for key in ("points", "time", "parameters"):
                np.testing.assert_array_equal(old[key], ref[key])
            time = ref["time"][-1:]
            np.testing.assert_array_equal(time, [1.0])
            points = ref["slice_points"]
            np.testing.assert_allclose(points[:, 0], xx.ravel(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(points[:, 1], yy.ravel(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(points[:, 2], spec["slice_z"], rtol=0, atol=1e-12)
            if cached:
                with np.load(rec["slice_prediction"], allow_pickle=False) as saved:
                    for key in ("points", "time", "parameters", "slice_points"):
                        np.testing.assert_array_equal(saved[key], ref[key])
                    delta = float(np.max(np.abs(saved["replay"] - old["prediction"])))
                    p = saved["slice_prediction"][-1].reshape(128, 128).T
            else:
                replay = predict(ref["parameters"], old["points"], time)
                delta = float(np.abs(replay - old["prediction"][-1:]).max())
                p = predict(ref["parameters"], points, time).reshape(128, 128).T
            if not np.isfinite(delta) or delta > spec["replay_tolerance"]:
                raise ValueError(f"GPU replay outside published tolerance at ID {rec['index']}: {delta}")
            r = ref["slice_phi"][-1].reshape(128, 128).T
            meta = measures(axis, axis, p, r, 0)
            outside_crop = (xx < .30) | (xx > .70) | (yy < .30) | (yy > .70)
            if np.any(p[outside_crop] >= 0) or np.any(r[outside_crop] >= 0):
                raise ValueError("The fixed XY crop would remove ice")
            count = float(ref["positive_fraction"][-1]) * 128**3
            if not count.is_integer() or not 0 <= count <= 128**3 or count < np.sum(r > 0):
                raise ValueError("Native 3D ice occupancy disagrees with slice")
            status = "in plane" if meta["reference_plane_front"] else ("melted" if count == 0 else "off plane")
            rows.append(dict(sample_id=rec["index"], t_seconds=5, z_over_L=spec["slice_z"],
                             reference_positive_nodes_128cube=int(count), reference_state=status,
                             original_grid_replay_max_abs=delta, **meta))
            fields.append((axis, axis, p, r))
    return fields, rows, dict(**backend, original_grid_replay_tolerance=spec["replay_tolerance"],
                              reference_grid="128 × 128 × 128", xy_limits=[.30, .70])


def electropolish(spec, records):
    report = read(spec["evaluation"])
    if report["model"] != spec["checkpoint"] or report["count"] != 64 or report["status"] != "passed":
        raise ValueError("FD101 evaluation disagrees with pinned final checkpoint or test set")
    with np.load(spec["prediction"]) as bundle:
        if bundle["time"][-1] != 1:
            raise ValueError("Unexpected terminal time")
        times = bundle["time"]
        prediction = bundle["prediction"][:, -1, ..., spec["phase_channel"]]
        ids = bundle["surface_ids"]
        xx, yy = bundle["X"], bundle["Y"]
    x, y = xx[0], yy[:, 0]
    grid_x, grid_y = np.meshgrid(x, y)
    np.testing.assert_array_equal(grid_x, xx)
    np.testing.assert_array_equal(grid_y, yy)
    if prediction.shape != (64, 51, 101):
        raise ValueError("Unexpected shape for local FD101 comparison")
    rows, fields = [], []
    for rec in records:
        i = rec["index"]
        with np.load(rec["reference"]) as ref:
            meta = json.loads(str(ref["metadata_json"]))
            if (meta["index"] != i or meta["surface_id"] != ids[i] or meta["kind"] != "local101"
                    or rec["prediction"] != spec["prediction"] or ref["physical_time"][-1] != 5):
                raise ValueError(f"Local FD101 identity or time mismatch for ID {i}")
            for key, value in (("X", xx), ("Y", yy), ("time", times)):
                np.testing.assert_array_equal(ref[key], value)
            p = prediction[i]
            r = ref["fields"][-1, ..., spec["phase_channel"]]
            meta = measures(x, y, p, r, spec["interface_level"])
            if not meta["pino_plane_front"] or not meta["reference_plane_front"]:
                raise ValueError(f"Missing terminal front at ID {i}")
            rows.append(dict(sample_id=i, surface_id=int(ids[i]), t_seconds=5, **meta))
            fields.append((x, y, p, r))
    return fields, rows, dict(xy_limits=[[0, 1], [0, .5]], reference_grid="101 × 51")


def draw(case, fields, rows, base, *, reference_label=None):
    ice = case == "icemelting3d"
    nrows, ncols = (4, 6) if ice else (6, 4)
    level, cmap, limits = (0, "RdBu", (-1, 1)) if ice else (.5, "coolwarm", (0, 1))
    height_mm = 132 if ice else 159
    ref_label = reference_label or ("Native reference" if ice else "Local FD101")
    with mpl.rc_context(style()):
        fig, axes = plt.subplots(nrows, ncols, figsize=(170/25.4, height_mm/25.4))
        fig.subplots_adjust(left=.026, right=.975, bottom=.12 if ice else .10,
                            top=.965, wspace=.10, hspace=.27)
        for ax, (x, y, p, r), row in zip(axes.flat, fields, rows, strict=True):
            dx, dy = x[1] - x[0], y[1] - y[0]
            np.testing.assert_allclose(np.diff(x), dx, rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.diff(y), dy, rtol=0, atol=1e-12)
            extent = [x[0]-dx/2, x[-1]+dx/2, y[0]-dy/2, y[-1]+dy/2]
            panel = ax.imshow(p, extent=extent, origin="lower", cmap=cmap, vmin=limits[0],
                              vmax=limits[1], interpolation="bilinear", interpolation_stage="data")
            for a, crossing, color, ls, lw in ((p, row["pino_plane_front"], COLORS["PINO"], "-", 1.0),
                                               (r, row["reference_plane_front"], COLORS["reference"], DASHES, .65)):
                if crossing:
                    contours = ax.contour(x, y, a, levels=[level], colors=[color], linestyles=[ls], linewidths=[lw])
                    if not any(len(path) > 1 for path in contours.allsegs[0]):
                        raise ValueError(f"Missing declared contour for ID {row['sample_id']}")
            label = f"ID {row['sample_id']}"
            if ice and row["reference_state"] != "in plane":
                label += " · " + row["reference_state"]
            ax.set_title(label, fontsize=6, loc="left", pad=2.1)
            ax.set(xticks=[], yticks=[], aspect="equal",
                   xlim=(.30, .70) if ice else (0, 1), ylim=(.30, .70) if ice else (0, .5))
            for spine in ax.spines.values():
                spine.set_linewidth(.35)
                spine.set_color("#555555")
        handles = [Line2D([], [], color=COLORS["PINO"], lw=1, label="PINO"),
                   Line2D([], [], color=COLORS["reference"], lw=.75, ls=DASHES, label=ref_label)]
        fig.legend(handles=handles, title="Interface", title_fontsize=6, loc="center left",
                   bbox_to_anchor=(.08, .055), ncol=2, handlelength=2)
        bar = fig.colorbar(panel, cax=fig.add_axes([.57, .054, .31, .013]), orientation="horizontal",
                           ticks=[limits[0], level, limits[1]])
        bar.solids.set_rasterized(False)
        bar.ax.set_title("PINO phase", fontsize=6, pad=3)
        bar.ax.tick_params(length=2, pad=1.5)
        bar.outline.set_linewidth(.35)
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".pdf"), dpi=300, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    with fitz.open(base.with_suffix(".pdf")) as doc:
        page = doc[0]
        labels = page.get_text().splitlines()
        for row in rows:
            if not any(v.split(" · ")[0] == f"ID {row['sample_id']}" for v in labels):
                raise ValueError(f"Missing PDF ID {row['sample_id']}")
        if set(("PINO", "PINO phase", ref_label)) - set(labels) or len(page.get_image_info()) != 24:
            raise ValueError("Incorrect field panel count or legend")
        for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
            for line in block["lines"]:
                for s in line["spans"]:
                    if ("Helvetica" not in s["font"] or not 4.99 <= s["size"] <= 7.01
                            or not page.rect.contains(fitz.Rect(s["bbox"]))):
                        raise ValueError(f"Unexpected or clipped text in {base}")
        for xref, _, _, name, *_ in page.get_fonts():
            if "Helvetica" not in name or not doc.extract_font(xref)[3]:
                raise ValueError(f"PDF font not embedded: {name}")
    return dict(figure_mm=[170, height_mm], colormap=cmap, display_interpolation="Bilinear, at native grid points",
                level=level, color_limits=limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    base = args.assets / (args.case + "-terminal24")
    spec, records, cohort = source_and_selection(args.case)
    load = melting if args.case == "icemelting3d" else electropolish
    fields, rows, method = load(spec, records)
    reference_label = "Local FD128" if "FD128" in cohort["numerical_reference"] else None
    figure = draw(args.case, fields, rows, base, reference_label=reference_label)
    with base.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    command = ("env OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false "
               "PYTHONPATH=.:src:/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_melting_electropolish_terminal "
               f"--assets assets/pino-case-coverage --case {args.case}")
    receipt = dict(case=args.case, source_figure=cohort["source_figure"], checkpoint=cohort["checkpoint"],
                   checkpoint_sha256=cohort["checkpoint_sha256"], config=spec["config"], selection=SELECTION,
                   sample_ids=[r["sample_id"] for r in rows], terminal_time_seconds=5,
                   reference=cohort["numerical_reference"], inputs=[{k:r[k] for k in ("index","reference","prediction")}
                   for r in records], physics=method, figure=figure, font=spec["style"]["font_file"],
                   numpy=np.__version__, matplotlib=mpl.__version__, plot_command=command,
                   outputs={ext: str(base.with_suffix("."+ext)) for ext in ("png", "pdf", "csv")})
    base.with_suffix(".json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
