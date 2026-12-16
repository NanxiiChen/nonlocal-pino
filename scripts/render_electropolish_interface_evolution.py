"""Measure the moving half-phase front on all 64 matched Electropolish test profiles."""

import argparse
import csv
import hashlib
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


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay_history(archive, cohort, config, source, prediction_path):
    """Recover all 21 times with the main run's archived FiLM operator."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from ml_collections import ConfigDict

    from examples.electropolish2d import operator_training
    from examples.electropolish2d.operator_pairing import validate_reference_identity
    from nonlocal_pinn.training.runtime import configure_gpu_policy

    expected_operator = source / "examples/electropolish2d/operator_training.py"
    if Path(operator_training.__file__).resolve() != expected_operator.resolve():
        raise ValueError(f"Launch the replay with {source} and its src directory first on PYTHONPATH")
    validate_reference_identity(config, read(cohort["source_config"]))
    cfg = ConfigDict(config)
    configure_gpu_policy(cfg.train.gpu_policy)
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", cfg.train.matmul_precision)
    if jax.default_backend() != "gpu":
        raise RuntimeError("Use the same JAX GPU backend as the main figure for replay")
    net = operator_training._build_network(cfg.arch, cfg.operator.image_shape, jax.random.key(0))
    net = eqx.tree_deserialise_leaves(archive["checkpoint"], net)
    bank = Path(cohort["inputs"])
    time = np.asarray(cohort["times"])
    np.testing.assert_array_equal(time, np.linspace(0, 1, 21))
    surface_ids = read(bank.with_name("manifest.json"))["surface_ids"]
    with np.load(bank, allow_pickle=False) as inp:
        xx, yy = inp["X"], inp["Y"]
        images, initial = inp["images"], inp["initial"]
        np.testing.assert_allclose(inp["time"], time, atol=np.finfo(np.float32).eps, rtol=0)
    points = jnp.asarray(np.column_stack((xx.ravel(), yy.ravel())), dtype=jnp.float32)
    times = jnp.asarray(time, dtype=jnp.float32)

    @eqx.filter_jit
    def predict(model, image, known):
        return operator_training.predict_fields(model, image, points, times, known, cfg)

    prediction = np.empty((64, 21, 51, 101), dtype=np.float64)
    for i, image, known in zip(range(64), images, initial, strict=True):
        fields = np.asarray(predict(net, jnp.asarray(image), jnp.asarray(known)))
        prediction[i] = fields.reshape(21, 51, 101, 2)[..., 0]
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, prediction=prediction, X=xx, Y=yy, time=time,
                        surface_ids=surface_ids, checkpoint_sha256=archive["checkpoint_sha256"])


def measure(manifest, prediction_path, replay):
    entry, = [row for row in read(manifest)["figures"] if row["example"] == "electropolish2d"]
    spec = read(entry["original_style_specification"])
    table, = [row for row in read(entry["specification"])["rows"] if row["example"] == entry["example"]]
    ranked_records = entry["source_figure"]
    archive = read(ranked_records)
    config = read(archive["config"])
    scores = read(archive["score_receipt"])
    report = read(scores["archived_evaluation"])
    cohort = read(Path(scores["archived_evaluation"]).with_name("local_monitor.json"))
    source = Path(scores["archived_evaluation"]).parents[1] / "source"
    checkpoint_hash = digest(table["checkpoint"])
    if (Path(ranked_records).resolve() != Path(table["gallery"]["source_receipt"]).resolve()
            or any(item["checkpoint"] != table["checkpoint"] for item in (archive, scores, report))
            or any(item["checkpoint_sha256"] != checkpoint_hash for item in (archive, scores, table))
            or not config["train"]["iterations"] == table["checkpoint_step"] == 15000
            or report["status"] != "passed" or report["samples"] != 64
            or spec["phase_channel"] != 0 or spec["interface_level"] != .5):
        raise ValueError("Expected the featured full-JVP FiLM 15k checkpoint and verified test cohort")
    if replay:
        replay_history(archive, cohort, config, source, prediction_path)
    scale = config["nondim"]
    length_um = scale["L_c"] * 1e6
    with np.load(prediction_path, allow_pickle=False) as bundle:
        if bundle["checkpoint_sha256"].item() != table["checkpoint_sha256"]:
            raise ValueError("The phase history does not belong to the selected checkpoint")
        prediction = bundle["prediction"]
        surface_ids = bundle["surface_ids"]
        time = bundle["time"]
        xx, yy = bundle["X"], bundle["Y"]
    np.testing.assert_array_equal(time, scores["times"])
    np.testing.assert_array_equal(time, cohort["times"])
    np.testing.assert_array_equal(surface_ids, read(Path(cohort["inputs"]).with_name("manifest.json"))["surface_ids"])
    panel_indices = np.searchsorted(time, spec["normalized_times"])
    np.testing.assert_array_equal(time[panel_indices], spec["normalized_times"])
    main_fields = Path(ranked_records).with_name("phase_display_fields.npz")
    with np.load(main_fields, allow_pickle=False) as saved:
        np.testing.assert_array_equal(xx[0], saved["x"])
        np.testing.assert_array_equal(yy[:, 0], saved["y"])
        # Independent float32 GPU evaluations can differ slightly. Check all
        # 320 panels, then apply the main renderer's tolerance to every score.
        main_prediction = saved["prediction"]
        panel_delta = np.max(np.abs(prediction[:, panel_indices] - main_prediction))
        np.testing.assert_allclose(prediction[:, panel_indices], main_prediction, atol=2e-6, rtol=0)
        main_reference = saved["reference"]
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
    if ([r["index"] for r in records] != list(range(64)) or cohort["indices"] != list(range(64))
            or [r["id"] for r in table["scores"]] != list(range(64))
            or [r["reference"] for r in records] != cohort["references"]):
        raise ValueError("Expected all 64 matched profiles in original ID order")
    with np.load(records[0]["reference"], allow_pickle=False) as first:
        indices = np.searchsorted(first["time"], time)
    data, score_deltas = [], []
    for record in records:
        i = record["index"]
        with np.load(record["reference"], allow_pickle=False) as ref:
            meta = json.loads(str(ref["metadata_json"]))
            if (meta["kind"] != "local101" or meta["index"] != i or meta["surface_id"] != surface_ids[i]
                    or meta["spec"]["nondim"] != scale):
                raise ValueError(f"Unmatched local FD101 input or length/time scale for test ID {i}")
            np.testing.assert_array_equal(ref["X"], xx)
            np.testing.assert_array_equal(ref["Y"], yy)
            np.testing.assert_allclose(ref["time"][indices], time, atol=1e-15, rtol=0)
            np.testing.assert_allclose(ref["physical_time"][indices], seconds, atol=1e-12, rtol=0)
            phase = ref["fields"][..., spec["phase_channel"]][indices]
        np.testing.assert_array_equal(phase[panel_indices], main_reference[i])
        pooled = np.linalg.norm(prediction[i] - phase) / np.linalg.norm(phase)
        terminal = np.linalg.norm(prediction[i, -1] - phase[-1]) / np.linalg.norm(phase[-1])
        actual = np.asarray([pooled, terminal])
        expected = np.asarray([record["error"], record["terminal"]])
        tabulated = [table["scores"][i]["pooled"], table["scores"][i]["terminal"]]
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-8)
        np.testing.assert_allclose(actual, tabulated, rtol=3e-6, atol=2e-8)
        score_deltas.append(np.abs(actual - expected))
        pair = [profile_measures(field, x, y, spec["interface_level"]) for field in (prediction[i], phase)]
        data.append(pair)
    provenance = dict(
        main_manifest=str(manifest), ranked_records=ranked_records, config=archive["config"],
        checkpoint=archive["checkpoint"], checkpoint_sha256=archive["checkpoint_sha256"],
        evaluation=scores["archived_evaluation"], prediction=str(prediction_path),
        prediction_sha256=digest(prediction_path), inputs=cohort["inputs"], main_fields=str(main_fields),
        source=str(source), main_score_receipt=archive["score_receipt"],
        verified_main_panels=len(records)*len(panel_indices), max_abs_phase_delta=float(panel_delta),
        max_abs_pooled_error_delta=float(np.max(score_deltas, axis=0)[0]),
        max_abs_terminal_error_delta=float(np.max(score_deltas, axis=0)[1]),
        reference_paths_by_test_id=[r["reference"] for r in records],
        checkpoint_step=table["checkpoint_step"], time_indices=indices.tolist(), time_s=seconds.tolist(),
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


def main(manifest, output, font, prediction, replay):
    data, surface_ids, times, info = measure(manifest, prediction, replay)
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
    for key in ("manifest", "output", "font", "prediction"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--replay", action="store_true", help="Regenerate all phase fields on GPU before plotting")
    main(**vars(parser.parse_args()))
