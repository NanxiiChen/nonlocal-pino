"""Measure the moving half-phase front on all 64 matched Electropolish test profiles."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from scripts.render_channel_fem_comparison import style


def read(path):
    return json.loads(Path(path).read_text())


def profile_measures(phase, x, y, level):
    """Integrate the piecewise-linear front through the interpolated column crossings."""
    p = np.asarray(phase, dtype=np.float64)
    if not np.isfinite(p).all() or not ((p[:, 0] > level).all() and (p[:, -1] < level).all()):
        raise ValueError("Every column must begin in metal and end in electrolyte")
    lower, upper = p[:, :-1], p[:, 1:]
    crossed = ((lower > level) & (upper < level)) | ((lower < level) & (upper > level))
    roots = (p == level).sum(axis=1) + crossed.sum(axis=1)
    if not (roots == 1).all():
        raise ValueError("Expected exactly one half-phase root per time and vertical column")
    bracket = np.argmax((lower >= level) & (upper < level), axis=1)
    lo = np.take_along_axis(p, bracket[:, None, :], axis=1)[:, 0]
    hi = np.take_along_axis(p, bracket[:, None, :] + 1, axis=1)[:, 0]
    h = y[bracket] + (level - lo) / (hi - lo) * (y[bracket + 1] - y[bracket])
    weights = np.diff(x) / (x[-1] - x[0])
    mean = ((h[:, :-1] + h[:, 1:]) * (weights / 2)).sum(axis=1)
    left = h[:, :-1] - mean[:, None]
    right = h[:, 1:] - mean[:, None]
    variance = ((left**2 + left * right + right**2) * (weights / 3)).sum(axis=1)
    return np.stack((mean, np.sqrt(variance), mean[0] - mean), axis=-1)


def measure(manifest):
    entry, = [row for row in read(manifest)["figures"] if row["example"] == "electropolish2d"]
    spec = read(entry["original_style_specification"])
    config = read(spec["config"])
    ranked_records = entry["historical_companion_source_figure"]
    archive = read(ranked_records)
    report = read(spec["evaluation"])
    if (report["model"] != spec["checkpoint"] or archive["checkpoint"] != spec["checkpoint"]
            or report["status"] != "passed" or report["iterations"] != 10000):
        raise ValueError("Expected the published rolling 10k test evaluation")
    indices = np.asarray(report["regular_time_indices"])
    scale = config["nondim"]
    length_um = scale["L_c"] * 1e6
    with np.load(spec["prediction"], allow_pickle=False) as bundle:
        prediction = bundle["prediction"][..., spec["phase_channel"]][:, indices]
        surface_ids = bundle["surface_ids"]
        time = bundle["time"][indices]
        xx, yy = bundle["X"], bundle["Y"]
    seconds = time * scale["T_c"]
    np.testing.assert_allclose(seconds, np.arange(21) / 4, atol=1e-12, rtol=0)
    np.testing.assert_allclose(length_um, 100, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(xx, np.broadcast_to(xx[0], (51, 101)))
    np.testing.assert_array_equal(yy, np.broadcast_to(yy[:, :1], (51, 101)))
    x, y = xx[0] * length_um, yy[:, 0] * length_um
    if (prediction.shape != (64, 21, 51, 101) or np.any(np.diff(x) <= 0)
            or np.any(np.diff(y) <= 0) or len(np.unique(surface_ids)) != 64):
        raise ValueError("Expected 64 test profiles on the increasing 101 by 51 nodal grid")
    records = sorted(archive["records"], key=lambda row: row["index"])
    if [r["index"] for r in records] != list(range(64)):
        raise ValueError("Expected all original test IDs from 0 through 63")
    data = []
    for record in records:
        i = record["index"]
        if record["prediction"] != spec["prediction"]:
            raise ValueError(f"Unexpected prediction bundle for test ID {i}")
        with np.load(record["reference"], allow_pickle=False) as ref:
            meta = json.loads(str(ref["metadata_json"]))
            if (meta["kind"] != "local101" or meta["index"] != i or meta["surface_id"] != surface_ids[i]
                    or meta["spec"]["nondim"] != scale):
                raise ValueError(f"Unmatched local FD101 input or length/time scale for test ID {i}")
            np.testing.assert_array_equal(ref["X"], xx)
            np.testing.assert_array_equal(ref["Y"], yy)
            np.testing.assert_array_equal(ref["time"][indices], time)
            np.testing.assert_allclose(ref["physical_time"][indices], seconds, atol=1e-12, rtol=0)
            phase = ref["fields"][..., spec["phase_channel"]][indices]
        pooled = np.linalg.norm(prediction[i].astype(np.float64) - phase) / np.linalg.norm(phase)
        np.testing.assert_allclose(pooled, record["error"], rtol=1e-12, atol=0)
        pair = [profile_measures(field, x, y, spec["interface_level"]) for field in (prediction[i], phase)]
        data.append(pair)
    provenance = dict(
        main_manifest=str(manifest), ranked_records=ranked_records, config=spec["config"],
        checkpoint=spec["checkpoint"], evaluation=spec["evaluation"], prediction=spec["prediction"],
        reference_paths_by_test_id=[r["reference"] for r in records],
        checkpoint_step=report["iterations"], time_indices=indices.tolist(), time_s=seconds.tolist(),
        vertical_nodes=len(y), horizontal_nodes=len(x), profile_count=len(records),
        horizontal_length_um=float(np.ptp(x)), length_scale_um=length_um,
        interface_level=spec["interface_level"], verified_single_roots_per_method=len(x)*len(time)*len(records),
        definition="Linear interpolation in each column; join crossings by straight segments. "
                   "Integrate the height and its squared deviation exactly over the finite width. "
                   "Recession equals the method's own initial mean height minus its current mean height.",
        order="Increasing initial FD101 RMS roughness, tie-break by test ID. Rank 1 is smoothest.",
        numpy=np.__version__, matplotlib=mpl.__version__,
    )
    return np.asarray(data), surface_ids, seconds, provenance


def draw(data, order, times, output):
    fig = plt.figure(figsize=(170 / 25.4, 79 / 25.4))
    heat_axes = [fig.add_axes((left, 0.32, 0.239, 0.57)) for left in (0.072, 0.330)]
    time_edges = np.r_[times[0], (times[1:] + times[:-1]) / 2, times[-1]]
    rank_edges = np.arange(len(order) + 1) + 0.5
    norm = Normalize(0, np.ceil(data[:, :, :, 1].max()))
    for method, (ax, title) in enumerate(zip(heat_axes, ("Nonlocal PINO", "Local FD101"), strict=True)):
        image = ax.pcolormesh(time_edges, rank_edges, data[order, method, :, 1],
                              cmap="viridis", norm=norm, edgecolors="face", linewidths=0.04,
                              antialiased=False)
        ax.set(title=title, xticks=range(6), yticks=[1, 16, 32, 48, 64])
        ax.tick_params(length=2, pad=2)
    heat_axes[0].set_ylabel("Initial roughness rank")
    heat_axes[1].tick_params(axis="y", left=False, labelleft=False)
    fig.text(0.32, 0.208, "Time (s)", ha="center", fontsize=7)
    bar = fig.colorbar(image, cax=fig.add_axes((0.145, 0.138, 0.35, 0.017)), orientation="horizontal")
    bar.set_ticks([0, 2, 4, 6, norm.vmax])
    bar.ax.tick_params(length=2, pad=1)
    bar.set_label("RMS interface roughness (µm)", labelpad=1)

    ax = fig.add_axes((0.683, 0.32, 0.296, 0.57))
    pino, reference = data[:, 0, :, 2], data[:, 1, :, 2]
    low, high = np.percentile(reference, [10, 90], axis=0)
    band = ax.fill_between(times, low, high, color="#D5D5D5", label="FD101 10th–90th")
    refline, = ax.plot(times, np.median(reference, axis=0), "-.", lw=1.0,
                       color="#333333", label="FD101 median")
    pinline, = ax.plot(times, np.median(pino, axis=0), "-", color="#E64B35", lw=0.85,
                       marker="o", markevery=4, ms=2.3, label="PINO median")
    refline.set_zorder(pinline.get_zorder() + 0.1)
    ax.set(xlim=(0, 5), xticks=range(6), ylim=(-0.15, 8), yticks=[0, 2, 4, 6, 8],
           xlabel="Time (s)", ylabel="Mean interface recession (µm)")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(handles=[pinline, refline, band], loc="lower left", bbox_to_anchor=(0.05, 0.59),
              fontsize=5.5, borderaxespad=0, handlelength=2.1, labelspacing=0.25)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output.with_suffix(".png"), dpi=300, pil_kwargs={"optimize": True})
    plt.close(fig)
    return [float(norm.vmin), float(norm.vmax)]


def main(manifest, output, font):
    data, surface_ids, times, info = measure(manifest)
    ids = np.arange(len(data))
    order = np.lexsort((ids, data[:, 1, 0, 1]))
    ranks = np.argsort(order) + 1
    output.mkdir(parents=True, exist_ok=True)
    base = output / "electropolish2d-interface-evolution"
    with base.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["test_id", "surface_id", "initial_fd101_roughness_rank", "time_s",
                         *[f"{method}_{metric}_um" for method in ("pino", "fd101")
                           for metric in ("mean_height", "rms_roughness", "mean_recession")]])
        for i in ids:
            for k, t in enumerate(times):
                writer.writerow([i, surface_ids[i], ranks[i], t, *data[i, :, k].ravel()])
    with mpl.rc_context(style(font.resolve(strict=True))):
        limits = draw(data, order, times, base)
    info.update(font=str(font.resolve()), figure_mm=[170, 79], roughness_color_limits_um=limits,
                test_ids_in_heatmap_order=order.tolist(),
                recession_band="10th and 90th percentiles across the FD101 geometries at each saved time.",
                methods=["PINO", "FD101"],
                median_initial_rms_um=np.median(data[:, :, 0, 1], axis=0).tolist(),
                median_terminal_rms_um=np.median(data[:, :, -1, 1], axis=0).tolist(),
                median_terminal_recession_um=np.median(data[:, :, -1, 2], axis=0).tolist())
    base.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "output", "font"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(**vars(parser.parse_args()))
