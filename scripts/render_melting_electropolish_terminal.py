"""Render terminal interfaces for 24 test IDs selected independently of error."""
import argparse
import csv
import json
from pathlib import Path

import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import style
from scripts.render_electropolish_main_figure import phase_error, scientific_error_label
from scripts.render_melting_electropolish_errors import digest, electro_display, featured, ice_cache


CASES = ("icemelting3d", "electropolish2d")
SELECTION = "Sort the 64 test IDs, then take zero-based ranks rint(linspace(0, 63, 24))."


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


def melting(spec, records, proof):
    axis = np.arange(128) / 127
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    rows, fields = [], []
    for rec in records:
        with np.load(rec["prediction"]) as old, np.load(rec["reference"]) as ref:
            for key in ("points", "time", "parameters"):
                np.testing.assert_array_equal(old[key], ref[key])
            time = ref["time"][-1:]
            np.testing.assert_array_equal(time, [1.0])
            # Score the original volume queries. The center slice and crop are display-only.
            volume = phase_error(old["prediction"][-1], ref["phi"][-1])
            if volume["spatial_nodes"] != 24**3 or ref["points"].shape != (24**3, 3):
                raise ValueError("Expected 24³ evaluation nodes for the melting volume error")
            points = ref["slice_points"]
            np.testing.assert_allclose(points[:, 0], xx.ravel(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(points[:, 1], yy.ravel(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(points[:, 2], spec["slice_z"], rtol=0, atol=1e-12)
            with np.load(rec["slice_prediction"], allow_pickle=False) as saved:
                if str(saved["checkpoint_sha256"]) != proof["checkpoint_sha256"]:
                    raise ValueError(f"Wrong ice weights for ID {rec['index']}")
                for key in ("points", "time", "parameters", "slice_points"):
                    np.testing.assert_array_equal(saved[key], ref[key])
                delta = float(np.max(np.abs(saved["replay"] - old["prediction"])))
                p = saved["slice_prediction"][-1].reshape(128, 128).T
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
                             phase_relative_l2=volume["relative_l2"],
                             reference_positive_nodes_128cube=int(count), reference_state=status,
                             original_grid_replay_max_abs=delta, **meta))
            fields.append((axis, axis, p, r))
    return fields, rows, dict(original_grid_replay_tolerance=spec["replay_tolerance"],
                              reference_grid="128 × 128 × 128", xy_limits=[.30, .70])


def electropolish(display, records):
    x, y = display["x"], display["y"]
    xx, yy = np.meshgrid(x, y)
    rows, fields = [], []
    for rec in records:
        i = rec["index"]
        with np.load(rec["reference"], allow_pickle=False) as ref:
            identity = json.loads(str(ref["metadata_json"]))
            if (identity["index"] != i or identity["kind"] != "local101"
                    or ref["time"][-1] != 1 or ref["physical_time"][-1] != 5):
                raise ValueError(f"Local FD101 identity or time mismatch for ID {i}")
            np.testing.assert_array_equal(ref["X"], xx)
            np.testing.assert_array_equal(ref["Y"], yy)
            p = display["prediction"][i, -1]
            r = ref["fields"][-1, ..., 0]
            np.testing.assert_array_equal(display["reference"][i, -1], r)
            meta = measures(x, y, p, r, .5)
            if not meta["pino_plane_front"] or not meta["reference_plane_front"]:
                raise ValueError(f"Missing terminal front at ID {i}")
            rows.append(dict(sample_id=i, surface_id=int(identity["surface_id"]), t_seconds=5,
                             phase_relative_l2=phase_error(p, r)["relative_l2"], **meta))
            fields.append((x, y, p, r))
    return fields, rows, dict(xy_limits=[[0, 1], [0, .5]], reference_grid="101 × 51")


def draw(case, fields, rows, base, phase_style):
    ice = case == "icemelting3d"
    nrows, ncols = 4, 6
    level = 0 if ice else .5
    cmap, limits = phase_style["cmap"], phase_style["limits"]
    width_mm, height_mm = 170, 130 if ice else 84
    error_style = dict(phase_style, figure_mm=[width_mm, height_mm])
    bar_height = 90 if ice else 58
    bar_rect = [phase_style["colorbar_x_mm"], (height_mm - bar_height) / 2,
                phase_style["colorbar_width_mm"], bar_height]
    contour = dict(colors=phase_style["contour_color"], linestyles=phase_style["contour_linestyle"],
                   linewidths=phase_style["contour_linewidth"])
    with mpl.rc_context(style()):
        fig, axes = plt.subplots(nrows, ncols, figsize=(width_mm/25.4, height_mm/25.4))
        fig.subplots_adjust(left=5/width_mm, right=153.5/width_mm,
                            bottom=5/height_mm, top=1-5/height_mm,
                            wspace=.09, hspace=.40 if ice else .81)
        for ax, (x, y, p, r), row in zip(axes.flat, fields, rows, strict=True):
            if p.min() < limits[0] - 1e-6 or p.max() > limits[1] + 1e-6:
                raise ValueError(f"Phase exceeds shared color scale for ID {row['sample_id']}")
            dx, dy = x[1] - x[0], y[1] - y[0]
            np.testing.assert_allclose(np.diff(x), dx, rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.diff(y), dy, rtol=0, atol=1e-12)
            extent = [x[0]-dx/2, x[-1]+dx/2, y[0]-dy/2, y[-1]+dy/2]
            panel = ax.imshow(p, extent=extent, origin="lower", cmap=cmap, vmin=limits[0],
                              vmax=limits[1], interpolation="bilinear", interpolation_stage="data")
            if row["reference_plane_front"]:
                contours = ax.contour(x, y, r, levels=[level], **contour)
                if not any(len(path) > 1 for path in contours.allsegs[0]):
                    raise ValueError(f"Missing declared contour for ID {row['sample_id']}")
            ax.set_title(f"Sample {row['display_sample']}", fontsize=6, pad=2.1)
            ax.set(xticks=[], yticks=[], aspect="equal",
                   xlim=(.30, .70) if ice else (0, 1), ylim=(.30, .70) if ice else (0, .5))
            for spine in ax.spines.values():
                spine.set_linewidth(phase_style["axes_linewidth"])
            box = ax.get_position()
            label = scientific_error_label(fig, (box.x0 + box.x1) * width_mm / 2,
                                           box.y0 * height_mm - 2.8, row["phase_relative_l2"], error_style)
            if label["width_mm"] > box.width * width_mm:
                raise ValueError(f"Error label exceeds panel width for ID {row['sample_id']}")
        cax = fig.add_axes(np.asarray(bar_rect) / [width_mm, height_mm, width_mm, height_mm])
        bar = fig.colorbar(panel, cax=cax, orientation="vertical", ticks=[limits[0], level, limits[1]])
        bar.solids.set_rasterized(False)
        bar.ax.set_title("φ", fontsize=7, pad=phase_style["colorbar_label_pad_pt"])
        bar.ax.tick_params(length=2, pad=2)
        bar.outline.set_linewidth(phase_style["axes_linewidth"])
        fig.savefig(base.with_suffix(".png"), dpi=300)
        fig.savefig(base.with_suffix(".pdf"), dpi=300, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    with fitz.open(base.with_suffix(".pdf")) as doc:
        page = doc[0]
        labels = page.get_text().splitlines()
        samples = [label for label in labels if label.startswith("Sample ")]
        if samples != [f"Sample {i}" for i in range(1, 25)] or "φ" not in labels or len(page.get_image_info()) != 24:
            raise ValueError("Incorrect sample labels, color scale or field panel count")
        if len([text for text in labels if text.startswith("Rel.")]) != len(rows):
            raise ValueError("Missing instantaneous relative error labels")
        permitted_fonts = {"Helvetica", "DejaVuSans-Oblique"}
        for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
            for line in block["lines"]:
                for s in line["spans"]:
                    if (s["font"] not in permitted_fonts or not 4.99 <= s["size"] <= 7.01
                            or not page.rect.contains(fitz.Rect(s["bbox"]))):
                        raise ValueError(f"Unexpected or clipped text in {base}")
        for xref, _, _, name, *_ in page.get_fonts():
            if name.split("+")[-1] not in permitted_fonts or not doc.extract_font(xref)[3]:
                raise ValueError(f"PDF font not embedded: {name}")
    return dict(figure_mm=[width_mm, height_mm], colormap=cmap, display_interpolation="Bilinear, at native grid points",
                level=level, color_limits=limits, reference_contour=contour, colorbar_rect_mm=bar_rect,
                error_grid="24³ original volume nodes" if ice else "101 × 51 original spatial nodes",
                error_metric="Equal-point phase relative L2 at 5 s against local FD",
                math_italic_font_file=error_style["math_italic_font_file"],
                sample_order="Sample 1 through Sample 24 in row-major order. See display_sample and sample_id in CSV.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    base = args.assets / (args.case + "-terminal24")
    row, source, proof = featured(args.case)
    positions = np.rint(np.linspace(0, 63, 24)).astype(int)
    if args.case == "icemelting3d":
        path, cache, spec = ice_cache(source, proof)
        records = [cache["records"][i] for i in positions]
        fields, rows, method = melting(spec, records, proof)
        method.update(slice_manifest=str(path), slice_manifest_sha256=digest(path),
                      prepare=cache["command"], device=cache["device"])
    else:
        path, display = electro_display(source)
        records = [dict(source["records"][i], prediction=str(path)) for i in positions]
        fields, rows, method = electropolish(display, records)
        method.update(display_fields=str(path), display_fields_sha256=digest(path))
    for pos, result in zip(positions, rows, strict=True):
        score = row["scores"][pos]
        if score["id"] != result["sample_id"]:
            raise ValueError("Terminal sample ID differs from main score")
        np.testing.assert_allclose(result["phase_relative_l2"], score["terminal"], rtol=0, atol=1e-13)
    rows = [dict(display_sample=number, **result) for number, result in enumerate(rows, start=1)]
    figure = draw(args.case, fields, rows, base, source["style"])
    with base.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    command = ("env OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts:/tmp/pino-pdf-audit "
               ".venv/bin/python -m scripts.render_melting_electropolish_terminal "
               f"--assets assets/pino-case-coverage --case {args.case}")
    receipt = dict(case=args.case, **proof, config=source["config"], selection=SELECTION,
                   sample_ids=[r["sample_id"] for r in rows], terminal_time_seconds=5,
                   reference=proof["numerical_reference"], inputs=[{k:r[k] for k in ("index","reference","prediction")}
                   for r in records], physics=method, figure=figure, font=source["style"]["font_file"],
                   numpy=np.__version__, matplotlib=mpl.__version__, plot_command=command,
                   outputs={ext: str(base.with_suffix("."+ext)) for ext in ("png", "pdf", "csv")})
    base.with_suffix(".json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
