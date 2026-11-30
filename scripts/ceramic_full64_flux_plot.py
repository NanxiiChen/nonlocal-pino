"""Plot all paired particle-wall fluxes, with the accepted case count in the figure."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import style


def draw(output):
    summary = json.loads((output/"flux_summary.json").read_text())
    with (output/"particle_flux.csv").open() as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update(style())
    fig, ax = plt.subplots(figsize=(170/25.4, 56/25.4))
    methods = (
        ("nonlocal_replay", "Nonlocal PINO", "#E64B35", "o"),
        ("fem_weak", "FEM-PINO", "#00A087", "s"),
        ("local_ad", "Local AD", "#4DBBD5", "^"),
        ("local_FEM", "Independent FEM", "#3C5488", "D"),
    )
    for method, label, color, marker in methods:
        accepted = sorted((int(r["test_id"]), float(r["flux_rms_um_per_s"])) for r in rows
                          if r["method"] == method and r["passed"] == "True")
        ids, values = zip(*accepted, strict=True)
        np.testing.assert_array_equal(ids, summary["passed_ids"])
        if np.min(values) <= 0:
            raise ValueError("Log scale requires positive wall RMS values")
        ax.plot(ids, np.array(values)*1000, marker=marker, markersize=2.8, mew=0.6, mfc="none",
                color=color, linestyle="none", label=label)
    ax.set(xlim=(-1,64), xticks=[0,7,15,23,31,39,47,55,63], xlabel="Test geometry ID",
           ylabel="Particle-wall flux RMS (nm/s)", yscale="log")
    ax.yaxis.set_major_locator(FixedLocator([.5, 1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{y:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", alpha=.15, lw=.42)
    ax.set_axisbelow(True)
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0,1.035), borderaxespad=0,
              columnspacing=1.1, handletextpad=.15, handlelength=1.1)
    ax.text(1, 1.065, f"Reconstructed {len(ids)}/{summary['total_test_ids']}", ha="right",
            va="bottom", transform=ax.transAxes, fontsize=6)
    fig.subplots_adjust(left=.09, right=.98, bottom=.205, top=.80)
    fig.savefig(output/"particle-wall-flux.pdf", metadata={"CreationDate":None, "ModDate":None})
    fig.savefig(output/"particle-wall-flux.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    draw(parser.parse_args().output)
