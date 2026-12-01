"""Draw the phase error trajectory of every channel in the main figure's cohort."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import style
from scripts.render_electropolish_main_figure import phase_error


ROOT = Path(__file__).resolve().parents[1]
STEM = "channel_nsch2d_phase_errors"


def read(path):
    return json.loads(Path(path).read_text())


def measure():
    original = read(ROOT/"artifacts/channel_main_figure_icefire_r.json")
    publication = read(ROOT/"artifacts/pino_main_figures.json")
    main = next(f for f in publication["figures"] if f["example"] == "channel_nsch2d")
    ranked = next(f for f in read(ROOT/main["specification"])["cases"] if f["case"] == "channel")
    bank = read(original["reserved_manifest"])
    evaluation = read(original["reserved_evaluation"])
    ids = [r["index"] for r in bank["cases"]]
    if sorted(ids) != [0, 1, 2] or bank["count"] != main["cohort_count"] or evaluation["geometries"] != len(ids):
        raise ValueError("Unexpected reserved channel cohort")
    if (original["checkpoint"] != ranked["checkpoint"] or original["checkpoint_step"] != 20000
            or Path(evaluation["run"]) != Path(ranked["checkpoint"]).parent):
        raise ValueError("Primary figure and saved evaluation must share the same final 20k checkpoint")
    trajectories = {}
    pooled = {}
    for case in ranked["selected"]:
        i = case["index"]
        target = next(r for r in bank["cases"] if r["index"] == i)
        expected_pred = Path(ranked["checkpoint"]).parent / "unseen3" / f"case_{i:03d}" / "prediction.npz"
        if Path(case["reference"]) != Path(target["root"])/"bdf-fine.npz" or Path(case["prediction"]) != expected_pred:
            raise ValueError(f"Primary figure and recorded fields disagree for channel {i}")
        with np.load(case["prediction"]) as p, np.load(case["reference"]) as r:
            for key in ("points", "time", "amplitudes"):
                np.testing.assert_array_equal(p[key], r[key])
            np.testing.assert_array_equal(p["amplitudes"], target["amplitudes"])
            np.testing.assert_array_equal(p["reference"], r["fields"])
            times = p["time"]
            field, ref = p["fields"][..., 0], r["fields"][..., 0]
        np.testing.assert_array_equal(times, np.arange(13)*0.5)
        if field.shape != ref.shape or field.shape != (13, 3840):
            raise ValueError(f"Unexpected space-time phase array for channel {i}")
        pooled[i] = phase_error(field, ref)["relative_l2"]
        np.testing.assert_allclose(pooled[i], case["error"], rtol=0, atol=2e-12)
        rows = []
        for t, prediction, reference in zip(times, field, ref, strict=True):
            d = phase_error(prediction, reference)
            rows.append(dict(geometry_id=i, model_time=t, normalized_time=t/times[-1],
                             phase_error_pct=100*d["relative_l2"], error_norm=d["numerator_norm"],
                             reference_norm=d["denominator_norm"], spatial_points=d["spatial_nodes"]))
        shown = [row["phase_error_pct"]/100 for row in rows if row["model_time"] in original["times"]]
        np.testing.assert_allclose(shown, case["panel_errors"], rtol=0, atol=2e-12)
        trajectories[i] = rows
    by_error = sorted(pooled, key=lambda i: (pooled[i], i))
    np.testing.assert_array_equal(sorted(trajectories), sorted(ids))
    np.testing.assert_array_equal(by_error, main["samples"])
    np.testing.assert_allclose([pooled[i] for i in by_error], main["phase_errors"], rtol=0, atol=2e-12)
    return trajectories


def render(output):
    trajectories = measure()
    output.mkdir(parents=True, exist_ok=True)
    with (output/f"{STEM}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trajectories[0][0]), lineterminator="\n")
        writer.writeheader()
        for i in sorted(trajectories):
            writer.writerows(trajectories[i])
    colors = ("#E64B35", "#3C5488", "#00A087")
    with mpl.rc_context(style()):
        fig, ax = plt.subplots(figsize=(106/25.4, 49/25.4))
        for i, color, marker in zip(sorted(trajectories), colors, ("o", "s", "^"), strict=True):
            ax.plot([r["normalized_time"] for r in trajectories[i]], [r["phase_error_pct"] for r in trajectories[i]],
                    color=color, marker=marker, lw=1, ms=2.7, mfc="white", mew=.65, label=f"ID {i}")
        ax.set(xticks=np.linspace(0, 1, 5), xlabel="Normalized time (t/T)",
               ylabel="Phase relative L² error (%)")
        ax.set_ylim(bottom=0)
        ax.legend(ncols=3, loc="upper left")
        ax.spines[["right", "top"]].set_visible(False)
        fig.subplots_adjust(left=.133, right=.963, bottom=.24, top=.94)
        fig.savefig(output/f"{STEM}.pdf", metadata={"CreationDate":None, "ModDate":None})
        fig.savefig(output/f"{STEM}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    render(p.parse_args().output)
