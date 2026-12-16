"""Render the 34k rolling Spinodal field evolution and its complete FEM test cohort."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.tri import Triangulation
import numpy as np

from scripts.render_channel_fem_comparison import style
from scripts.render_electropolish_main_figure import scientific_error_label
from scripts.render_spinodal_main_figure import display_vertices


def read_json(path):
    return json.loads(path.read_text())


def read_fields(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data}


def save(figure, output, stem):
    figure.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(output / f"{stem}.png", dpi=300, pil_kwargs={"optimize": True})
    plt.close(figure)


def display_mesh(data, query):
    """Project only the reference contour. Colors and errors use the original centroids."""
    vertices, cells = query["mesh_points"], query["mesh_cells"]
    triangles = vertices[cells]
    np.testing.assert_allclose(triangles.mean(axis=1), data["points"], atol=1e-12, rtol=0)
    for name in ("points", "holes", "volumes"):
        np.testing.assert_array_equal(query[name], data[name])
    areas = query["volumes"]
    edges = triangles[:, 1:] - triangles[:, :1]
    np.testing.assert_allclose(np.abs(np.linalg.det(edges)) / 2, areas, rtol=1e-12, atol=0)
    return dict(triangles=triangles, holes=data["holes"], mesh=Triangulation(*vertices.T, triangles=cells),
                vertex_fem=display_vertices(data["fem"], cells, areas, len(vertices)))


def draw_phase(axis, data, values, geometry, norm, cmap, *, reference):
    cx, cy = geometry["center"]
    a, b = geometry["axes"]
    cells = PolyCollection(
        data["triangles"], cmap=cmap, norm=norm, edgecolors="face",
        linewidths=0.04, antialiaseds=False,
    )
    cells.set_array(values)
    axis.add_collection(cells)
    wall_style = dict(fill=False, linewidth=0.43, edgecolor="#333333")
    if reference is not None:
        if not reference.min() < 0 < reference.max():
            raise ValueError("Expected the displayed FEM field to cross zero")
        axis.tricontour(data["mesh"], reference, levels=[0], colors="#333333",
                        linewidths=0.45, linestyles="--", zorder=2)
    wall_style["zorder"] = 3
    axis.add_patch(mpl.patches.Ellipse((cx, cy), 2 * a, 2 * b, **wall_style))
    wall_style.update(fill=True, facecolor="white")
    for x, y, radius in data["holes"]:
        axis.add_patch(mpl.patches.Circle((x, y), radius, **wall_style))
    axis.set(xlim=(cx - a - 0.006, cx + a + 0.006),
             ylim=(cy - b - 0.006, cy + b + 0.006), aspect="equal")
    axis.set_axis_off()


def field_scale(fig, norm, cmap, *, width_mm, height_mm, left_mm, bar_height, label):
    cax = fig.add_axes([left_mm / width_mm, (height_mm - bar_height) / (2 * height_mm),
                        2.2 / width_mm, bar_height / height_mm])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                       orientation="vertical", ticks=[norm.vmin, 0, norm.vmax])
    bar.ax.tick_params(length=2, pad=2)
    bar.ax.set_title(label, fontsize=7, pad=4)
    return bar


def error_label_style(width_mm, height_mm, font):
    return dict(
        figure_mm=(width_mm, height_mm), font_file=font, font_size=6,
        math_italic_font_file=Path(mpl.get_data_path()) / "fonts/ttf/DejaVuSans-Oblique.ttf",
        superscript_size=5, superscript_rise_pt=2.3, superscript_gap_pt=0.25,
    )


def field_gallery(predictions, selected, geometry, output, times, norm, cmap, font):
    width_mm, height_mm = 170, 90
    fig, axes = plt.subplots(3, len(times), figsize=(width_mm / 25.4, height_mm / 25.4))
    fig.subplots_adjust(left=6.8 / width_mm, right=153.5 / width_mm,
                        bottom=5.3 / height_mm, top=1 - 5.3 / height_mm,
                        wspace=0.065, hspace=0.24)
    error_style = error_label_style(width_mm, height_mm, font)
    for row, (rank, case) in enumerate(zip(("Best", "Middle", "Worst"), selected, strict=True)):
        for col, (t, error) in enumerate(zip(times, case["phase"]["by_time"], strict=True)):
            ax = axes[row, col]
            data = predictions[case["index"]]
            draw_phase(ax, data, data["phi"][col], geometry, norm, cmap, reference=data["vertex_fem"][col])
            if row == 0:
                ax.set_title(f"t = {t:g}", pad=3)
            if col == 0:
                ax.text(-0.08, 0.5, rank, transform=ax.transAxes,
                        rotation=90, ha="center", va="center")
            box = ax.get_position()
            scientific_error_label(fig, (box.x0 + box.x1) * width_mm / 2,
                                   box.y0 * height_mm - 2.8, error, error_style)
    field_scale(fig, norm, cmap, width_mm=width_mm, height_mm=height_mm,
                left_mm=157, bar_height=65, label="φ")
    save(fig, output, "spinodal-evolution")


def terminal_gallery(predictions, selected, geometry, output, norm, cmap, font):
    width_mm, height_mm = 170, 110
    error_style = error_label_style(width_mm, height_mm, font)
    fig, axes = plt.subplots(4, 6, figsize=(width_mm / 25.4, height_mm / 25.4))
    fig.subplots_adjust(left=2.5 / width_mm, right=153.5 / width_mm, bottom=5.5 / height_mm,
                        top=1 - 5 / height_mm, wspace=0.115, hspace=0.475)
    for panel, (ax, case) in enumerate(zip(axes.flat, selected, strict=True), start=1):
        data = predictions[case]
        draw_phase(ax, data, data["phi"][-1], geometry, norm, cmap, reference=data["vertex_fem"][-1])
        ax.set_title(f"Sample {panel}", fontsize=6, pad=2)
        box = ax.get_position()
        label = scientific_error_label(fig, (box.x0 + box.x1) * width_mm / 2,
                                       box.y0 * height_mm - 2.8, data["terminal_error"], error_style)
        if label["width_mm"] > box.width * width_mm:
            raise ValueError(f"Error label overflows for draw {case}")
    field_scale(fig, norm, cmap, width_mm=width_mm, height_mm=height_mm,
                left_mm=157, bar_height=78, label="φ")
    save(fig, output, "spinodal-terminal24")


def error_figure(rows, selected, output):
    fig, ax = plt.subplots(figsize=(170 / 25.4, 55 / 25.4))
    ids = np.array([row["index"] for row in rows])
    errors = 100 * np.array([row["phase"]["pooled"] for row in rows])
    base = ids[0]
    ax.scatter(ids - base, errors, s=7, facecolors="none", edgecolors="#3C5488", linewidths=0.8)
    ax.axhline(5, ls=":", lw=0.7, color="#555555")
    ax.text(63.6, 5.16, "5%", ha="right", va="bottom", fontsize=5.5)
    ax.scatter(
        [row["index"] - base for row in selected],
        [100 * row["phase"]["pooled"] for row in selected],
        color="#E64B35", s=9, zorder=3, label="Shown in main figure",
    )
    ax.legend(loc="upper left")
    ax.set(xlabel=f"Test draw ID − {base:,}", ylabel="Phase space-time error (%)",
           xlim=(-1, 64), xticks=[0, 8, 16, 24, 32, 40, 48, 56, 63])
    ax.set_ylim(bottom=0, top=errors.max() * 1.14)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.099, right=0.987, bottom=0.228, top=0.956)
    save(fig, output, "spinodal-errors")


def render(publication, output, font):
    pub = read_json(publication)
    current = read_json(Path(pub["primary_result"]))
    study = Path(pub["raw_study"])
    rows = sorted(current["rows"], key=lambda row: row["index"])
    if (pub["status"] != "passed" or current["status"] != "passed" or
            pub["checkpoint_sha256"] != current["checkpoint_sha256"] or
            [row["index"] for row in rows] != list(range(2000000, 2000064))):
        raise ValueError("Expected the published 34k rolling test on 64 independent FEM geometries")
    times = np.array(read_json(study / "cohort-freeze.json")["physical_times"])
    np.testing.assert_array_equal(times, [0, 0.75, 1.5, 2.25, 3])
    ranked = sorted(rows, key=lambda row: (row["phase"]["pooled"], row["index"]))
    ranks = {row["index"]: rank for rank, row in enumerate(ranked, start=1)}
    selected = [ranked[index] for index in (0, 31, 63)]
    selected_ids = [row["index"] for row in selected]
    np.testing.assert_array_equal(selected_ids, pub["field_selection"]["indices"])
    positions = np.rint(np.linspace(0, len(rows) - 1, 24)).astype(int)
    terminal_ids = [rows[index]["index"] for index in positions]
    displayed = set(selected_ids) | set(terminal_ids)
    field_data = {}
    for row in rows:
        index = row["index"]
        path = study / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Saved prediction differs from publication for {index}")
        data = read_fields(path)
        reference = read_fields(study / "fem" / str(index) / "reference.npz")
        np.testing.assert_array_equal(data["fem"], reference["phi"])
        np.testing.assert_array_equal(data["points"], reference["points"])
        np.testing.assert_array_equal(data["time"], times)
        np.testing.assert_array_equal(reference["time"], times)
        error = np.linalg.norm(data["phi"] - data["fem"]) / np.linalg.norm(data["fem"])
        np.testing.assert_allclose(error, row["phase"]["pooled"], rtol=1e-12, atol=0)
        if index in displayed:
            by_time = np.linalg.norm(data["phi"] - data["fem"], axis=1) / np.linalg.norm(data["fem"], axis=1)
            np.testing.assert_allclose(by_time, row["phase"]["by_time"], rtol=1e-12, atol=0)
            query = read_fields(study / "fem" / str(index) / "queries.npz")
            np.testing.assert_array_equal(query["volumes"], reference["volumes"])
            field_data[index] = dict(phi=data["phi"], terminal_error=float(by_time[-1]),
                                     **display_mesh(data, query))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "spinodal-errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["draw_id", "rank", "phase_space_time_relative_l2_pct"])
        for row in rows:
            writer.writerow([row["index"], ranks[row["index"]], 100 * row["phase"]["pooled"]])
    terminal_time = times[-1]
    with (output / "spinodal-terminal24.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["panel", "draw_id", "cohort_id_position", "physical_time", "prediction_file",
                         "phase_relative_l2"])
        for panel, position in enumerate(positions, start=1):
            row = rows[position]
            writer.writerow([panel, row["index"], position + 1, terminal_time, study / row["file"],
                             field_data[row["index"]]["terminal_error"]])
    geometry = read_json(study / "physics-config.json")["geometry"]
    norm = Normalize(vmin=-1.0, vmax=1.0)
    cmap = LinearSegmentedColormap.from_list("phase", ["#3C5488", "#F7F7F7", "#E64B35"])
    font = font.resolve(strict=True)
    with mpl.rc_context(style(font)):
        field_gallery(field_data, selected, geometry, output, times, norm, cmap, font)
        terminal_gallery(field_data, terminal_ids, geometry, output, norm, cmap, font)
        error_figure(rows, selected, output)
    print("Draw IDs:", selected_ids, "Times:", times, "Phase scale:", (norm.vmin, norm.vmax))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("publication", "output", "font"):
        parser.add_argument("--" + key, type=Path, required=True)
    render(**vars(parser.parse_args()))
