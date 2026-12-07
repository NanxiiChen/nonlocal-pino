"""Compare completed development FEM measurements to the published explicit-wall run."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "artifacts/pino_three_method_figures.json"
FIELDS = ("phi", "velocity", "pressure", "chemical")
METRIC = ("Equal-point space-time relative L2 on one development FEM geometry. Phase uses 13 times. "
          "Joint velocity, pressure and chemical potential use the 12 positive times.")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    part = path.with_suffix(".partial.json")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def write_csv(path, rows):
    part = path.with_suffix(".partial.csv")
    with part.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def completed_rows(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def baseline():
    case = next(row for row in read(HISTORY)["cases"] if row["example"] == "channel_nsch2d")
    arm = next(row for row in case["arms"] if row["method"] == "nonlocal")
    rows = completed_rows(Path(arm["monitor"]))
    if ([r["step"] for r in rows] != case["steps"] or case["steps"] != list(range(0, 20001, 500))
            or len(case["monitor_ids"]) != 1 or any(r["reference"] != case["monitor_ids"][0] for r in rows)):
        raise ValueError("The archived development trajectory or checkpoint cadence changed")
    audit = read(case["source_provenance"])["data"]
    published = next(a for a in audit["arms"] if a["method"] == "nonlocal")
    np.testing.assert_array_equal([[r[k] for k in FIELDS] for r in rows],
                                  np.asarray(published["monitor_errors"])[:, 0, :])
    return Path(arm["run"]), rows


def development_metadata(run, old_run, reference):
    current, old = (read(p / "config.json") for p in (run, old_run))
    for key in ("geometry", "physical", "initial", "arch", "sample", "reference"):
        if current[key] != old[key]:
            raise ValueError(f"Matched development monitor requires the historical {key} configuration")
    for key in ("condition_batch", "train_conditions", "dataset_seed", "validation_manifest"):
        if current["operator"][key] != old["operator"][key]:
            raise ValueError(f"Changed training cohort configuration: {key}")
    for key in ("refresh_size", "refresh_every"):
        if current["operator"]["online"][key] != old["operator"]["online"][key]:
            raise ValueError(f"Changed rolling geometry schedule: {key}")
    if any(current["train"][k] != old["train"][k] for k in ("iterations", "seed", "compute_dtype")):
        raise ValueError("Changed budget, seed or field precision")
    with np.load(reference) as oracle, np.load(run / "evaluation_inputs.npz") as a, \
            np.load(old_run / "evaluation_inputs.npz") as b:
        np.testing.assert_array_equal(a["amplitudes"], b["amplitudes"])
        np.testing.assert_array_equal(a["amplitudes"], oracle["amplitudes"].astype(a["amplitudes"].dtype))
        np.testing.assert_array_equal(oracle["time"], np.arange(13) / 2)
        if oracle["fields"].shape != (13, 3840, 5) or oracle["points"].shape != (3840, 2):
            raise ValueError("Unexpected development FEM query shape")
        times = oracle["time"].tolist()
    return dict(reference=str(reference), reference_sha256=digest(reference), times=times, points=3840,
                seed=current["train"]["seed"], metric=METRIC, baseline_run=str(old_run),
                baseline_metrics_sha256=digest(old_run / "metrics.jsonl"), candidate_run=str(run),
                candidate_configuration_sha256=digest(run / "config.json"))


def compare(current, old):
    if [r["step"] for r in current] != [r["step"] for r in old[:len(current)]]:
        raise ValueError("Candidate records must be a complete chronological prefix of the 41 baseline records")
    result = []
    for new, prior in zip(current, old, strict=False):
        if new["reference"] != prior["reference"]:
            raise ValueError(f"Different development FEM file at step {new['step']}")
        for field in FIELDS:
            before, after = prior[field], new[field]
            if not math.isfinite(after) or after < 0:
                raise ValueError(f"Invalid {field} error at step {new['step']}")
            result.append(dict(step=new["step"], field=field, baseline_pct=100*before,
                               candidate_pct=100*after, change_pp=100*(after-before),
                               baseline_seconds=prior["elapsed"], candidate_seconds=new["elapsed"]))
    return result


def run_monitor(run, output, watch_seconds, plot):
    if not math.isfinite(watch_seconds) or watch_seconds < 0:
        raise ValueError("Watch interval must be finite and nonnegative")
    old_run, old = baseline()
    output.mkdir(parents=True, exist_ok=True)
    metadata = None
    previous = None
    while True:
        log = run / "metrics.jsonl"
        current = completed_rows(log) if log.is_file() else []
        if current and current != previous:
            if metadata is None:
                metadata = development_metadata(run, old_run, Path(old[0]["reference"]))
            rows = compare(current, old)
            write_csv(output / "matched-development.csv", rows)
            latest = rows[-len(FIELDS):]
            status = dict(**metadata, complete=len(current) == len(old), matched_steps=len(current),
                          step=current[-1]["step"], units="percent; signed candidate minus baseline in percentage points",
                          candidate_metrics=str(log), latest=latest)
            if plot:
                status["figure"] = plot_curves(rows, output)
            write_json(output / "status.json", status)
            print(f"step {status['step']}: " + ", ".join(
                f"{r['field']} {r['candidate_pct']:.4f}% (baseline {r['baseline_pct']:.4f}%, "
                f"{r['change_pp']:+.4f} pp)" for r in latest), flush=True)
            previous = current
        if len(current) == len(old) or not watch_seconds:
            if not current:
                print("Waiting for first complete development measurement", flush=True)
            return
        time.sleep(watch_seconds)


def plot_curves(rows, output):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from docs.tasks.ceramic_fem_comparison_figures import FONT, save, style

    size = [174, 61]
    with mpl.rc_context(style()):
        fig, axes = plt.subplots(1, 4, figsize=np.asarray(size)/25.4)
        fig.subplots_adjust(left=.068, right=.993, bottom=.23, top=.74, wspace=.34)
        for ax, field, label in zip(axes, FIELDS, ("Phase", "Velocity", "Pressure", "Chemical potential"), strict=True):
            data = [r for r in rows if r["field"] == field]
            steps = [r["step"]/1000 for r in data]
            for key, name, color, line in (("baseline_pct", "Explicit Neumann", "#4DBBD5", "--"),
                                            ("candidate_pct", "Natural closure", "#E64B35", "-")):
                ax.semilogy(steps, [r[key] for r in data], line, color=color, linewidth=.9,
                            marker="o", markersize=1.8, label=name)
            ax.set_title(label)
            ax.set_xlabel("Updates (thousands)")
            ax.set_xlim(0, 20)
            ax.set_xticks([0, 5, 10, 15, 20])
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        axes[0].set_ylabel("Rel. L² error (%)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2)
        save(fig, output / "matched-development", size, edit_label=("Explicit Neumann", "Explicit BC"))
    return dict(pdf=str(output / "matched-development.pdf"), png=str(output / "matched-development.png"),
                font=str(FONT), matplotlib=mpl.__version__, size_mm=size, smoothing="none")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch-seconds", type=float, default=0, help="Zero for one snapshot, positive for polling")
    parser.add_argument("--plot", action="store_true", help="Also render the four unsmoothed development curves")
    args = parser.parse_args()
    run_monitor(args.run.resolve(), args.output.resolve(), args.watch_seconds, args.plot)
