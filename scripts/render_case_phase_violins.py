"""Render the complete test cohorts as one log-scale phase-error violin plot."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy.stats import gaussian_kde

from docs.tasks.ceramic_fem_comparison_figures import style


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "assets/pino-case-coverage"
CHANNEL_SCORES = DATA / "channel-ranked64.csv"
FIGURE_MM = (135, 68)
DISPLAY_LABELS = {
    "Confined Spinodal": "Spinodal",
    "Two-phase channel": "Two-phase flow",
}



def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def phase_ratios(rows, id_column, value_column, expected_ids, divisor=100.0):
    records = sorted((int(r[id_column]), float(r[value_column])) for r in rows)
    if [i for i, _ in records] != list(expected_ids):
        raise ValueError(f"Incomplete or repeated geometry IDs in {value_column}")
    return np.array([i for i, _ in records]), np.array([v for _, v in records]) / divisor


def cohort_data(channel64=CHANNEL_SCORES):
    """Keep the rolling-pool observations used by both historical channel comparisons."""
    data = {}
    # The per-case tables now follow the ranked main figures. The archived
    # five-case observations already contain the original errors as ratios.
    archived = read_rows(DATA / "phase-error-violins.csv")
    for label, first in (("Ice melting", 2), ("Electropolish", 0)):
        data[label] = phase_ratios([r for r in archived if r["case"] == label],
                                   "sample_id", "phase_relative_l2", range(first, first + 64), divisor=1.0)
    data["Confined Spinodal"] = phase_ratios(read_rows(DATA / "spinodal-errors.csv"),
        "draw_id", "phase_space_time_relative_l2_pct", range(2000000, 2000064))
    data["Two-phase channel"] = phase_ratios(read_rows(channel64),
        "draw_id", "phase_relative_l2", range(3, 67), divisor=1.0)
    ceramic = read_rows(ROOT / "assets/ceramic-full64/case_errors.csv")
    data["Ceramic corrosion"] = phase_ratios([r for r in ceramic if r["method"] == "nonlocal_replay"],
        "test_id", "phi_relative_l2_pct", range(64))
    return data


def render(output, channel64=CHANNEL_SCORES):
    render_cohorts(output, cohort_data(channel64))


def render_cohorts(output, cohorts):
    output.mkdir(parents=True, exist_ok=True)
    base = output / "phase-error-violins"
    observations = []
    statistics = []
    labels = []
    colors = ["#8491B4", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F"]
    with mpl.rc_context(style()):
        fig, ax = plt.subplots(figsize=tuple(mm / 25.4 for mm in FIGURE_MM))
        for pos, ((case, (ids, ratios)), color) in enumerate(zip(cohorts.items(), colors, strict=True)):
            if np.any(~np.isfinite(ratios)) or np.any(ratios <= 0):
                raise ValueError(f"Expected positive finite relative errors for {case}")
            n = len(ratios)
            labels.append(DISPLAY_LABELS.get(case, case))
            observations.extend(dict(case=case, sample_id=int(i), phase_relative_l2=v)
                                for i, v in zip(ids, ratios, strict=True))
            summary = dict(case=case, n=n, median=np.median(ratios), minimum=min(ratios), maximum=max(ratios))
            logged = np.log10(ratios)
            kde = gaussian_kde(logged, bw_method="scott")
            bw = float(np.sqrt(kde.covariance[0, 0]))
            grid = np.linspace(logged.min()-3*bw, logged.max()+3*bw, 400)
            levels = 10**grid
            widths = kde(grid)
            widths *= .35/widths.max()
            ax.fill_betweenx(levels, pos-widths, pos+widths, facecolor=color,
                             edgecolor="#424242", linewidth=.6, alpha=.9, zorder=2)
            q1, med, q3 = np.quantile(ratios, [.25,.5,.75], method="linear")
            for value, pattern in ((q1, (0,(1.5,1.3))), (med, "-"), (q3,(0,(1.5,1.3)))):
                radius = float(np.interp(value, levels, widths))
                ax.plot([pos-radius, pos+radius], [value, value], ls=pattern,
                        lw=.8 if value==med else .55, color="#292929", zorder=3,
                        solid_capstyle="butt", dash_capstyle="butt")
            summary.update(q25=q1, q75=q3, bandwidth_log10=bw)
            statistics.append(summary)
        ax.set_yscale("log")
        ax.set_xticks(range(len(cohorts)), labels)
        ticks = [.0005,.001,.003,.01,.03,.1,.3]
        lo, hi = ax.get_ylim()
        ax.set_yticks([v for v in ticks if lo <= v <= hi],
                      [f"{v:g}" for v in ticks if lo <= v <= hi])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(-.55,len(cohorts)-.45)
        ax.set_ylabel("Space-time relative phase error")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E6E6E6", lw=.45)
        ax.tick_params(axis="x", length=0, pad=5)
        ax.spines[["top","right"]].set_visible(False)
        fig.subplots_adjust(left=.14, right=.985, bottom=.16, top=.975)
        fig.savefig(base.with_suffix(".pdf"), metadata={"CreationDate":None,"ModDate":None})
        fig.savefig(base.with_suffix(".png"), dpi=300)
        plt.close(fig)
    with base.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(observations[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(observations)
    metadata = dict(reference_metric="Equal-point full space-time phase relative L2 for each test ID",
                    smoothing="Gaussian KDE in log10(error), Scott bandwidth, three-bandwidth tails, equal maximum width",
                    quartiles="Linear empirical quartiles in raw error.",
                    figure_mm=list(FIGURE_MM), display_labels=dict(zip(cohorts, labels, strict=True)),
                    statistics=statistics)
    base.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--channel64", type=Path, default=CHANNEL_SCORES,
                        help="Validated 64-channel ranking CSV (defaults to the current gallery)")
    args = parser.parse_args()
    render(args.output, args.channel64)
