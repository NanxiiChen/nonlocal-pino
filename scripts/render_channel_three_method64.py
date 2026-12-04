"""Render the paired held-out 64-channel comparison from its saved error report.

From the repository root run
    PYTHONPATH=.:src:/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_channel_three_method64
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from scripts.pino_comparison_plot import COLORS, LABELS, METHODS, draw_log_violin, panels, save, style


ROOT = Path(__file__).resolve().parents[1]
FIELDS = {"phi": "Phase", "velocity": "Velocity", "pressure": "Pressure", "chemical": "Chemical potential"}
STEM = "channel_nsch2d_three_method_distribution64"
ERROR_COLUMNS = tuple(f"{field}_relative_l2" for field in FIELDS)
COLUMNS = ("sample_number", "draw_id", "method", *ERROR_COLUMNS)


def comparison(report, ranking):
    data = json.loads(report.read_text())
    if (data["status"] != "passed" or data["units"] != "fraction" or data["fields"] != list(FIELDS)
            or data["sample_count"] != 64 or [arm["method"] for arm in data["arms"]] != list(METHODS)):
        raise ValueError("The report must contain the three accepted final checkpoints in publication order")
    with ranking.open(newline="") as stream:
        previous = list(csv.DictReader(stream))
    identities = [(int(row["sample_number"]), int(row["draw_id"])) for row in previous]
    expected = list(zip(range(1, 65), range(3, 67), strict=True))
    if identities != expected:
        raise ValueError("Expected the existing channel gallery’s 64 held-out geometries in manifest order")

    values = np.empty((64, len(METHODS), len(FIELDS)), dtype=np.float64)
    for method_index, arm in enumerate(data["arms"]):
        if [(case["sample_number"], case["draw_id"]) for case in arm["cases"]] != identities:
            raise ValueError(f"Unpaired samples for {arm['method']}")
        for i, case in enumerate(arm["cases"]):
            for j, field in enumerate(FIELDS):
                norms = case["norms"][field]
                squared = np.asarray([norms["numerator"], norms["denominator"]], dtype=float)
                if not np.isfinite(squared).all() or np.any(squared <= 0):
                    raise ValueError(f"Invalid squared norms for {arm['method']} sample {i+1}, {field}")
                error = case["errors"][field]
                np.testing.assert_allclose([error, norms["error"]], np.sqrt(squared[0] / squared[1]), rtol=1e-12, atol=0)
                values[i, method_index, j] = error

    published_phase = np.array([float(row["phase_relative_l2"]) for row in previous])
    nonlocal_index = METHODS.index("nonlocal")
    replay_gap = data["arms"][nonlocal_index]["maximum_relative_gap_to_published_phase64"]
    if not 0 <= replay_gap <= data["historical_field_replay_tolerance"]:
        raise ValueError("Nonlocal phase replay exceeded the field tolerance")
    # The triangle inequality bounds the change in error by ||new-old|| / ||FEM||.
    bound = replay_gap * (1 + published_phase)
    if np.any(np.abs(values[:, nonlocal_index, 0] - published_phase) > bound + 1e-12):
        raise ValueError("Nonlocal phase errors do not match the published 64-case gallery within the replay gap")
    return data["arms"], identities, values


def export_csv(path, arms, identities, values):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for (sample, draw), methods in zip(identities, values, strict=True):
            for method, fields in zip(METHODS, methods, strict=True):
                writer.writerow((sample, draw, method, *fields))

    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [(int(r["sample_number"]), int(r["draw_id"]), r["method"]) for r in rows] != [
        (sample, draw, method) for sample, draw in identities for method in METHODS
    ]:
        raise ValueError("CSV method or sample order changed")
    exported = np.array([[float(row[field]) for field in ERROR_COLUMNS] for row in rows]).reshape(values.shape)
    np.testing.assert_array_equal(exported, values)
    for i, arm in enumerate(arms):
        for statistic, compute in (("mean", np.mean), ("median", np.median)):
            expected = [arm[statistic][field] for field in FIELDS]
            np.testing.assert_allclose(compute(exported[:, i, :], axis=0), expected, rtol=1e-12, atol=0)


def render(report, ranking, output_dir):
    arms, identities, values = comparison(report, ranking)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / STEM
    export_csv(base.with_suffix(".csv"), arms, identities, values)
    fields = [{"key": key, "label": label} for key, label in FIELDS.items()]
    with matplotlib.rc_context(style()):
        fig, axes, size = panels({"fields": fields}, distribution=True)
        for j, ax in enumerate(axes):
            for i, color in enumerate(COLORS):
                errors = values[:, i, j]
                draw_log_violin(ax, errors, i, color)
            ax.set_xticks(range(len(METHODS)), [label.replace(" ", "\n", 1) for label in LABELS])
            ax.margins(x=.12)
        save(fig, base, size)
    print(f"Verified {len(identities)} paired geometries, {values.size} errors and the editable PDF at {base}.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts/channel_three_method64.json")
    parser.add_argument("--ranking", type=Path, default=ROOT / "assets/pino-case-coverage/channel-ranked64.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets/pino-studies")
    args = parser.parse_args()
    render(args.report, args.ranking, args.output_dir)
