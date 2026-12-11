"""Render the completed ice-melting ablations against the local FD trajectories."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
from PIL import Image

from docs.tasks.ceramic_fem_comparison_figures import FONT, log_axis, save, style
from scripts.pino_comparison_plot import COLORS, draw_log_violin
from scripts.render_electro_time_derivatives import COLORS as TEMPORAL_COLORS


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "artifacts/melting_ablation_fd_evaluation.json"
TIMING = ROOT / "artifacts/melting_time_derivative_results.json"
REFERENCE_EVALUATION = ROOT / "artifacts/melting_pino_fd_evaluation.json"
CASE_IDS = list(range(2, 66))
TIMES = [0.0, 1.25, 2.5, 3.75, 5.0]
DERIVATIVE_ARMS = ["jvp", "bdf25", "bdf50", "bdf100", "bdf150", "bdf200"]
STUDIES = {
    "three_method": [
        ("spatial_operator", "nonlocal", "Nonlocal", COLORS[0], "o"),
        ("spatial_operator", "local_ad", "Local AD", COLORS[1], "^"),
        ("spatial_operator", "fem", "FEM PINO", COLORS[2], "s"),
    ],
    "time_fusion": [
        ("spatial_operator", "nonlocal", "Decoder FiLM", COLORS[0], "o"),
        ("time_features", "Joint query", "Joint query", COLORS[1], "^"),
    ],
}


def read(path):
    return json.loads(path.read_text())


def select(models, group, method):
    matches = [model for model in models if model["group"] == group and model["label"] == method]
    if len(matches) != 1:
        raise ValueError(f"Expected one frozen checkpoint for {group}/{method}")
    model = matches[0]
    if (model["step"] != 10000 or model["seed"] != 42
            or not model["published_terminal"]
            or model["original_test_ids"] != CASE_IDS
            or [case["case"] for case in model["per_case"]] != CASE_IDS):
        raise ValueError(f"Mismatched checkpoint or test cohort for {group}/{method}")
    return model


def scores(model, reference):
    records = [case["volume"][reference] for case in model["per_case"]]
    by_time = np.array([case["by_time_percent"] for case in records]) / 100
    pooled = np.array([case["pooled_percent"] for case in records]) / 100
    if (by_time.shape != (len(CASE_IDS), len(TIMES)) or pooled.shape != (len(CASE_IDS),)
            or not np.isfinite(by_time).all() or not np.isfinite(pooled).all()
            or np.any(by_time < 0) or np.any(pooled <= 0)):
        raise ValueError(f"Invalid phase values for {model['checkpoint']}")
    np.testing.assert_allclose(by_time.mean(axis=0),
                               np.array(model["cohort64"][reference]["mean_by_time_percent"]) / 100,
                               rtol=0, atol=1e-14)
    np.testing.assert_allclose(pooled.mean(), model["cohort64"][reference]["pooled"]["mean_percent"] / 100,
                               rtol=0, atol=1e-14)
    return by_time, pooled


def provenance(model, label, color):
    return dict(method=model["label"], label=label, color=color,
                seed=model["seed"], step=model["step"], checkpoint=model["checkpoint"],
                configuration=model["configuration"], predictions=model["cached_prediction_paths"])


def export(fig, root, stem, size_mm, directory, edit_label):
    key = Path(directory) / stem
    output = root / key
    output.parent.mkdir(parents=True, exist_ok=True)
    record = save(fig, output, size_mm, edit_label=edit_label)
    with Image.open(output.with_suffix(".png")) as image:
        width, height = image.size
    sizes = {extension: record["bytes"][f".{extension}"] for extension in ("pdf", "png")}
    budget = 192 * 1024 if directory == "assets/pino-time-derivatives" else 1024 ** 2
    if any(not 0 < n < budget for n in sizes.values()):
        raise ValueError(f"Figure exceeds its file budget: {stem}")
    record.update(stem=stem, png=str(key.with_suffix(".png")), pdf=str(key.with_suffix(".pdf")),
                  width=width, height=height, bytes=sizes, maximum_file_bytes=budget)
    return record


def study_figures(models, group, variants, root):
    size = [85, 60]
    timeline, ax_time = plt.subplots(figsize=np.array(size) / 25.4)
    timeline.subplots_adjust(left=.205, right=.98, bottom=.20, top=.87)
    ax_time.spines[["top", "right"]].set_visible(False)
    ax_time.set_xticks(TIMES, [f"{time:g}" for time in TIMES])
    ax_time.set_xlabel("Physical time (s)")
    ax_time.set_ylabel("Rel. L² error")
    ax_time.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_time.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax_time.margins(x=.04, y=.06)

    distribution, ax_dist = plt.subplots(figsize=np.array(size) / 25.4)
    distribution.subplots_adjust(left=.205, right=.98, bottom=.20, top=.96)
    log_axis(ax_dist)
    ax_dist.spines[["top", "right"]].set_visible(False)
    ax_dist.set_ylabel("Rel. L² error")
    ax_dist.set_xticks(range(len(variants)), [variant[2] for variant in variants])
    ax_dist.margins(x=.13)

    curves, densities = [], []
    for position, (kind, key, label, color, marker) in enumerate(variants):
        model = select(models, kind, key)
        by_time, pooled = scores(model, "fd")
        mean = by_time.mean(axis=0)
        line, = ax_time.plot(TIMES, mean, color=color, marker=marker, lw=.9, ms=2.8,
                             mec="white", mew=.35, label=label)
        np.testing.assert_array_equal(line.get_xdata(), TIMES)
        np.testing.assert_array_equal(line.get_ydata(), mean)
        source = provenance(model, label, color)
        curves.append(dict(**source, values=by_time.tolist(), mean=mean.tolist()))
        densities.append(dict(**source, **draw_log_violin(ax_dist, pooled, position, color)))

    timeline.legend(*ax_time.get_legend_handles_labels(), ncol=len(variants), loc="upper center",
                    bbox_to_anchor=(.59, .982), handlelength=1.35, columnspacing=1.0)
    edit_label = ("Local AD", "Local FE") if group == "three_method" else ("Joint query", "Joint model")
    directory = "assets/pino-studies"
    curve = export(timeline, root, f"icemelting3d_{group}_fd_physical_time", size, directory, edit_label)
    curve.update(kind=f"{group}_physical_time", abscissa="Physical time of each stored field",
                 statistic="Arithmetic mean across the matched 64 ellipsoids at each physical time",
                 series=curves)
    violin = export(distribution, root, f"icemelting3d_{group}_fd_distribution", size, directory, edit_label)
    violin.update(kind=f"{group}_distribution", densities=densities,
                  kde="Log10 Gaussian KDE, Scott bandwidth, three-bandwidth tails and sample quartiles")
    return curve, violin


def derivative_figure(models, historical, root):
    if (historical["status"] != "passed" or historical["example"] != "icemelting3d"
            or [row["arm"] for row in historical["results"]] != DERIVATIVE_ARMS):
        raise ValueError("Require all six qualified historical cold-time measurements")
    records = []
    for timing in historical["results"]:
        arm = timing["arm"]
        model = select(models, "time_derivative", arm.upper())
        _, direct = scores(model, "direct")
        _, pooled = scores(model, "fd")
        if (timing["checkpoint"] != model["checkpoint"] or timing["configuration"] != model["configuration"]
                or timing["test_ids"] != CASE_IDS or timing["steps"] != model["step"]
                or timing["sample_count"] != len(CASE_IDS) or timing["channels"] != ["phi"]
                or not np.isfinite(timing["cold_process_seconds"]) or timing["cold_process_seconds"] <= 0):
            raise ValueError(f"Historical cold time does not match the rescored checkpoint: {arm}")
        np.testing.assert_allclose(direct, np.asarray(timing["channel_errors"])[:, 0], rtol=0, atol=1e-12)
        derivative = timing["time_derivative"]
        intervals = None if arm == "jvp" else int(arm[3:])
        if ((intervals is None and derivative["kind"] != "jvp")
                or (intervals is not None and (derivative["kind"] != "bdf2" or derivative["intervals"] != intervals))):
            raise ValueError(f"Unexpected time derivative configuration: {arm}")
        color = TEMPORAL_COLORS["jvp" if intervals is None else "bdf2"]
        records.append(dict(**provenance(model, timing["arm"].upper(), color), intervals=intervals,
                            errors=pooled.tolist(), mean=float(pooled.mean()), sd=float(pooled.std(ddof=1)),
                            cold_process_seconds=timing["cold_process_seconds"]))

    jvp, *bdf = records
    intervals = [row["intervals"] for row in bdf]
    means = np.array([row["mean"] for row in bdf])
    sd = np.array([row["sd"] for row in bdf])
    size = [170, 64]
    fig, (accuracy, cost) = plt.subplots(1, 2, figsize=np.array(size) / 25.4)
    fig.subplots_adjust(left=.105, right=.985, bottom=.20, top=.92, wspace=.43)
    for ax, label in ((accuracy, "(a)"), (cost, "(b)")):
        ax.set_xticks(intervals)
        ax.set_xlabel("BDF2 time intervals")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-.23, 1.015, label, transform=ax.transAxes, fontsize=7)
    accuracy.plot(intervals, means, "o-", color=bdf[0]["color"], lw=1.05, ms=3, mec="white",
                  mew=.55, label="BDF2")
    accuracy.fill_between(intervals, means - sd, means + sd, color=bdf[0]["color"], alpha=.18, lw=0)
    accuracy.axhline(jvp["mean"], color=jvp["color"], lw=1.05, label="JVP")
    accuracy.axhspan(jvp["mean"] - jvp["sd"], jvp["mean"] + jvp["sd"], color=jvp["color"], alpha=.13, lw=0)
    accuracy.set_ylabel("Rel. L² error")
    accuracy.legend(loc="upper right", handlelength=1.5)
    cost.plot(intervals, [row["cold_process_seconds"] for row in bdf], "o-", color=bdf[0]["color"],
              lw=1.05, ms=3, mec="white", mew=.55)
    cost.axhline(jvp["cold_process_seconds"], color=jvp["color"], lw=1.05)
    cost.set_ylabel("Cold training time (s)")
    record = export(fig, root, "icemelting3d_time_derivatives_fd", size, "assets/pino-time-derivatives",
                    ("BDF2", "FD method"))
    record.update(kind="time_derivatives", arms=records,
                  uncertainty="One sample standard deviation across the matched 64 ellipsoids",
                  timing="Original measured cold process from launch through exit, including training-time monitoring")
    return record


def render(output):
    result = read(EVALUATION)
    qualification = read(REFERENCE_EVALUATION)
    if (result["cohort_case_count"] != 64 or result["times_seconds"] != TIMES
            or result["fd_nodes_per_axis"] != 128 or result["fd_dt_star"] != 0.0125
            or [case["case"] for case in qualification["per_case"]] != CASE_IDS
            or any(result[key] != qualification[key] for key in ("times_seconds", "fd_nodes_per_axis", "fd_dt_star"))):
        raise ValueError("Expected the qualified 64-case matched 128³ local FD reference")
    reference_paths = [case["reference_fd"] for case in qualification["per_case"]]
    figures = []
    with matplotlib.rc_context(style()):
        for group, variants in STUDIES.items():
            figures.extend(study_figures(result["models"], group, variants, output))
        figures.append(derivative_figure(result["models"], read(TIMING), output))
    record = dict(schema="melting_fd_ablation_figures_v1", status="passed",
                  reference_kind="local_FD", fd_nodes_per_axis=result["fd_nodes_per_axis"],
                  fd_dt_star=result["fd_dt_star"], test_ids=CASE_IDS, times_seconds=TIMES,
                  reference_paths=reference_paths,
                  metric="Physical phase relative L² on 24³ equal-weight volume queries. "
                         "Endpoint distributions pool all five frames before division.",
                  score_source=str(EVALUATION.relative_to(ROOT)), timing_source=str(TIMING.relative_to(ROOT)),
                  reference_source=str(REFERENCE_EVALUATION.relative_to(ROOT)), font=str(FONT),
                  math_font="DejaVu Sans (no mathematical glyphs used)",
                  software=dict(matplotlib=matplotlib.__version__, numpy=np.__version__),
                  reproduction="PYTHONPATH=/tmp/pino-pdf-audit .venv/bin/python -m "
                               "scripts.render_melting_fd_ablations --output NEW_DIRECTORY",
                  collection_bytes=sum(sum(figure["bytes"].values()) for figure in figures), figures=figures)
    path = output / "artifacts/melting_fd_ablation_figures.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    render(parser.parse_args().output.resolve())
