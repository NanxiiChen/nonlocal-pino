"""Compare the mid-passage or terminal PINO and FEM phase on all reserved channels."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from ml_collections import ConfigDict
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import style
from examples.channel_nsch2d.problem import walls
from scripts.render_channel_main_figure import load_fields, read_json


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/channel_main_figure_icefire_r.json"
STEM = "channel-terminal3"


def centroid_history(x, y, phase, cell_area):
    """Area and centroid of the diffuse droplet and its negative-phase core."""
    fraction = np.clip((1 - phase) / 2, 0, 1)
    amount = fraction * cell_area
    core = (phase < 0) * cell_area
    droplet_area, core_area = amount.sum(axis=(1, 2)), core.sum(axis=(1, 2))
    if np.any(droplet_area <= 0) or np.any(core_area <= 0):
        raise ValueError("Cannot place the centroid of an empty droplet")
    return dict(area=droplet_area, x=(amount * x).sum(axis=(1, 2)) / droplet_area,
                y=(amount * y).sum(axis=(1, 2)) / droplet_area,
                core_x=(core * x).sum(axis=(1, 2)) / core_area)


def midpass(fields, records, config, times):
    """Choose the common stored time with smallest mean FEM |centroid_x − L/2|."""
    history = {}
    midpoint = config.geometry.length / 2
    for i, record in enumerate(records[1:]):
        if record["label"] != f"reserved_{i:03d}":
            raise ValueError("Expected the complete reserved set in ID order")
        x, y, _, _, _, pred, ref = fields[i + 1]
        nx, ny = x.shape
        lower, upper = walls(x[:, 0], record["amplitudes"], config, xp=np)
        # Mapped midpoint quadrature: dx times local physical row height / ny.
        area = (config.geometry.length / nx) * (upper - lower)[:, None] / ny
        np.testing.assert_allclose(np.diff(y, axis=1), np.broadcast_to(
            (upper - lower)[:, None] / ny, (nx, ny - 1)), rtol=0, atol=1e-13)
        history[i] = {method: centroid_history(x, y, phase, area)
                      for method, phase in (("fem", ref), ("pino", pred))}
    distance = np.mean([np.abs(h["fem"]["x"] - midpoint) for h in history.values()], axis=0)
    core_distance = np.mean([np.abs(h["fem"]["core_x"] - midpoint) for h in history.values()], axis=0)
    frame = int(np.argmin(distance))  # times are strictly increasing; first wins an exact tie.
    rows = []
    selected = {}
    for i, h in history.items():
        for k, time in enumerate(times):
            row = dict(geometry_id=i, model_time=time,
                       normalized_time=time / config.physical.terminal_time,
                       selected=int(k == frame), channel_midpoint_x=midpoint,
                       cohort_mean_fem_abs_x_offset=distance[k],
                       cohort_mean_fem_core_abs_x_offset=core_distance[k])
            for method, obs in h.items():
                row.update({f"{method}_droplet_area": obs["area"][k],
                            f"{method}_centroid_x": obs["x"][k], f"{method}_centroid_y": obs["y"][k],
                            f"{method}_core_centroid_x": obs["core_x"][k]})
            rows.append(row)
            if k == frame:
                selected[i] = row
    return frame, rows, selected


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(output, snapshot):
    spec = read_json(SOURCE)
    config = ConfigDict(read_json(spec["config"]))
    if config.physical.terminal_time != 6 or spec["times"][-1] != 6:
        raise ValueError("Expected the matched t = 6 evaluation horizon")
    output.mkdir(parents=True, exist_ok=True)
    if snapshot == "midpass":
        with np.load(spec["records"][1]["reference"]) as data:
            saved_times = data["time"]
        np.testing.assert_array_equal(saved_times, np.arange(13) * .5)
        spec["times"] = saved_times.tolist()
    extent, fields, records = load_fields(spec)
    if snapshot == "midpass":
        frame, traces, selected = midpass(fields, records, config, spec["times"])
        write_rows(output / "channel-centroids.csv", traces)
        stem = "channel-midpass"
    else:
        frame, selected, stem = -1, {}, STEM
    time = float(spec["times"][frame])
    nx, ny = spec["grid_shape"]
    length, height = extent
    settings = spec["style"]
    palette = read_json(ROOT / settings["cmap_file"])
    if settings["cmap"] != palette["name"] + "_r" or settings["limits"] != [-1.2, 1.2]:
        raise ValueError("Expected the main figure's reversed icefire phase scale")
    cmap = ListedColormap(palette["colors"][::-1], name=settings["cmap"])
    norm = Normalize(*settings["limits"])
    width, page_height = 170, 74
    panel_width = 68
    panel_height = panel_width * height / length
    lefts = [13, 85]
    bottoms = [51, 31, 11]

    def rectangle(left, bottom, w, h):
        return [left / width, bottom / page_height, w / width, h / page_height]

    rows = []
    with mpl.rc_context(style()):
        fig = plt.figure(figsize=(width / 25.4, page_height / 25.4))
        for col, name in enumerate(("Nonlocal PINO", "Local FEM")):
            fig.text((lefts[col] + panel_width / 2) / width, .955, name,
                     ha="center", va="center", fontsize=7)
        fig.text(.038, .955, f"t = {time:g}", ha="center", va="center")
        for i, bottom in enumerate(bottoms):
            record = records[i + 1]
            if record["label"] != f"reserved_{i:03d}":
                raise ValueError("The gallery must show every reserved ID in order")
            x, y, wall_x, lower, upper, pred, ref = fields[i + 1]
            # Append just the outer half-cells, holding the nearest saved value
            # fixed from its sample centre to the actual wall, inlet or outlet.
            # All 96 x 40 interior coordinates and values remain unchanged.
            px = np.r_[0, x[:, 0], length]
            lo, hi = walls(px, record["amplitudes"], config, xp=np)
            eta = np.r_[0, (np.arange(ny) + .5) / ny, 1]
            mesh_y = lo[:, None] + (hi - lo)[:, None] * eta
            mesh_x = np.broadcast_to(px[:, None], mesh_y.shape)
            np.testing.assert_allclose(mesh_x[1:-1, 1:-1], x, rtol=0, atol=1e-13)
            np.testing.assert_allclose(mesh_y[1:-1, 1:-1], y, rtol=0, atol=1e-13)
            if np.any(np.diff(mesh_y, axis=1) <= 0) or np.any(upper <= lower):
                raise ValueError(f"Invalid mapped channel {i}")
            panel = record["panels"][frame]
            phase_pair = (pred[frame], ref[frame])
            phase_error = np.linalg.norm(pred[frame] - ref[frame]) / np.linalg.norm(ref[frame])
            np.testing.assert_allclose(phase_error, panel["relative_l2"], rtol=0, atol=1e-13)
            row = dict(geometry_id=i, model_time=time, normalized_time=time / config.physical.terminal_time,
                spatial_points=nx * ny, phase_error_pct=100 * phase_error,
                pooled_phase_error_pct=100 * record["pooled_phase_check"],
                predicted_phase_min=pred[frame].min(), predicted_phase_max=pred[frame].max(),
                fem_phase_min=ref[frame].min(), fem_phase_max=ref[frame].max(),
                prediction=record["prediction"], reference=record["reference"])
            if selected:
                row.update(selected[i])
            rows.append(row)
            fig.text(.038, (bottom + panel_height / 2) / page_height, f"ID {i}",
                     ha="center", va="center")
            for col, phase in enumerate(phase_pair):
                ax = fig.add_axes(rectangle(lefts[col], bottom, panel_width, panel_height))
                field = ax.pcolormesh(mesh_x, mesh_y, np.pad(phase, 1, mode="edge"),
                                      shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
                loops = ax.contour(x, y, phase, levels=[0], colors="white", linewidths=.45)
                if not any(len(seg) > 2 for seg in loops.allsegs[0]):
                    raise ValueError(f"Missing interface in channel {i}, column {col}")
                if selected:
                    method = ("pino", "fem")[col]
                    ax.plot(row[f"{method}_centroid_x"], row[f"{method}_centroid_y"],
                            "o", ms=2.6, markerfacecolor="white", markeredgecolor="#333333",
                            markeredgewidth=.5, zorder=5)
                ax.fill_between(wall_x, 0, lower, color=settings["wall_color"], lw=0, zorder=3)
                ax.fill_between(wall_x, upper, height, color=settings["wall_color"], lw=0, zorder=3)
                ax.plot(wall_x, lower, color=settings["wall_edge_color"], lw=.45, zorder=4)
                ax.plot(wall_x, upper, color=settings["wall_edge_color"], lw=.45, zorder=4)
                ax.set(xlim=(0, length), ylim=(0, height), yticks=[], aspect="equal", xticks=[])
                if i == len(bottoms) - 1:
                    ax.set(xticks=[0, length / 2, length], xlabel="x")
                    ax.tick_params(length=2, pad=2)
                    ax.xaxis.labelpad = 1
        bar = fig.colorbar(field, cax=fig.add_axes(rectangle(158, 24, 1.8, 32)),
                           ticks=settings["colorbar_ticks"])
        bar.ax.set_title("Phase", pad=3, fontsize=6)
        bar.ax.tick_params(length=2, pad=2)
        fig.savefig(output / f"{stem}.pdf", dpi=450, metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(output / f"{stem}.png", dpi=300)
        plt.close(fig)
    write_rows(output / f"{stem}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", choices=("terminal", "midpass"), default="terminal")
    args = parser.parse_args()
    render(args.output, args.snapshot)
