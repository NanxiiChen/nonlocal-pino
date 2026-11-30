"""Render the measured baffle trajectories and four actual tip bonds."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


FIGURE = "thin-baffle-visibility"
SIZE_MM = (170, 69)
INK = "#333333"
VISIBLE = "#E64B35"
RADIUS = "#3C5488"
STYLES = {
    "on": dict(label="Visibility on", color=VISIBLE, linewidth=1.05),
    "off": dict(label="Visibility off", color=RADIUS, linewidth=1.05,
                linestyle=(0, (4, 2))),
    "fem": dict(label="Local FEM", color=INK, linewidth=0.7, linestyle="-.",
                marker="o", markevery=(5, 10), markersize=2.5,
                markerfacecolor="white", markeredgewidth=0.65),
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def curves(directory):
    reference = read_rows(directory / "reference.csv")
    mass = read_rows(directory / "mass_exchange.csv")
    time = np.array([float(row["time"]) for row in reference])
    np.testing.assert_allclose(time, np.linspace(0., .025, 51), rtol=0, atol=1e-15)
    if len(mass) != 4 * len(time):
        raise ValueError("Expected four direct trajectories at the 51 reference times")
    series = {}
    for geometry in ("open", "sealed"):
        series[geometry, "fem"] = np.array(
            [float(row[geometry + "_fem_pct"]) for row in reference])
        for mode in ("on", "off"):
            case = [row for row in mass if (row["geometry"], row["visibility"]) == (geometry, mode)]
            np.testing.assert_allclose([float(row["time"]) for row in case], time,
                                       rtol=0, atol=1e-15)
            series[geometry, mode] = np.array([float(row["right_mass_pct"]) for row in case])
    if not np.isfinite(list(series.values())).all():
        raise ValueError("Non-finite right mass in figure input")
    return time, series


def tip_bonds(directory):
    # Specify nodes in half-cell units for four equal-x-span bonds from one node.
    anchor = (95, 97)
    targets = [(105, 103), (105, 101), (105, 93), (105, 91)]
    with np.load(directory / "graph.npz") as graph:
        nodes = graph["half_cell_points"]
        indices = {tuple(xy): k for k, xy in enumerate(nodes)}
        i, j = graph["i"], graph["j"]
        bonds = []
        for target in targets:
            edge, = np.flatnonzero((i == indices[anchor]) & (j == indices[target]))
            if graph["weight"][edge] <= 0:
                raise ValueError("The schematic requires positive candidate generator weights")
            physical = graph["points"][[i[edge], j[edge]]]
            bonds.append((physical, bool(graph["open_blocked"][edge])))
    if [blocked for _, blocked in bonds] != [False, False, True, True]:
        raise ValueError("The selected tip bonds no longer match their visibility labels")
    return bonds


def font_style(font):
    path = font.resolve(strict=True)
    font_manager.fontManager.addfont(path)
    family = font_manager.FontProperties(fname=path).get_name()
    resolved = Path(font_manager.findfont(font_manager.FontProperties(family=family),
                                          fallback_to_default=False)).resolve()
    if resolved != path or family != "Helvetica":
        raise ValueError(f"Expected Helvetica at {path}, resolved {family} at {resolved}")
    return {
        "font.family": [family], "font.size": 6, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.direction": "in", "ytick.direction": "in", "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "mathtext.fontset": "dejavusans", "mathtext.fallback": None,
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
    }


def draw_tip(ax, bonds):
    ax.set(xlim=(.455, .58), ylim=(.442, .524), aspect="equal")
    ax.axis("off")
    ax.add_patch(Rectangle((.49, .435), .02, .045, facecolor="#DBDBDB",
                           edgecolor="#777777", lw=.6))
    for points, blocked in bonds:
        color = RADIUS if blocked else VISIBLE
        ax.plot(*points.T, linestyle="--" if blocked else "-", color=color,
                lw=.9, marker="o", markersize=2.5, zorder=3)
    ax.text(.532, .51, "Kept", ha="left", va="center", fontsize=6)
    ax.text(.532, .46, "Removed", ha="left", va="center", fontsize=6)
    ax.text(.486, .446, "Wall", ha="right", va="center", fontsize=5.5)


def draw(data, font):
    time, series = curves(data)
    bonds = tip_bonds(data)
    with mpl.rc_context(font_style(font)):
        fig = plt.figure(figsize=np.array(SIZE_MM)/25.4)
        left = fig.add_axes((.073, .20, .279, .62))
        right = fig.add_axes((.400, .20, .279, .62), sharey=left)
        detail = fig.add_axes((.765, .20, .209, .235))
        tip = fig.add_axes((.761, .596, .214, .269))
        for x, label in ((.073, "(a)  Open tip"), (.400, "(b)  Sealed tip")):
            fig.text(x, .875, label, fontsize=7)
        fig.text(.735, .875, "(c)  Bonds at the open tip", fontsize=7)
        fig.text(.735, .486, "(d)  Open tip, low-mass detail", fontsize=7)
        for geometry, ax in (("open", left), ("sealed", right)):
            for mode in ("on", "off", "fem"):
                ax.plot(time, series[geometry, mode], **STYLES[mode])
            ax.tick_params(pad=2.5, length=2.5)
            ax.set(xlim=(0, time[-1]), xticks=[0, .005, .01, .015, .02, .025],
                   xticklabels=["0", ".005", ".010", ".015", ".020", ".025"],
                   xlabel="Physical time")
        ymax = max(values.max() for values in series.values())
        left.set_ylim(-.035 * ymax, 1.06 * ymax)
        left.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=4, integer=True))
        left.set_ylabel("Right mass (% of initial total)", labelpad=4)
        right.tick_params(labelleft=False)
        fig.legend(*left.get_legend_handles_labels(), loc="upper left",
                   bbox_to_anchor=(.073, .991), ncol=3, borderaxespad=0,
                   handletextpad=.6, handlelength=2.8, columnspacing=1.8)
        draw_tip(tip, bonds)
        for mode in ("on", "fem"):
            detail.plot(time, series["open", mode], **STYLES[mode])
        detail.set(xlim=(0, time[-1]), xticks=[0, .0125, .025],
                   xticklabels=["0", ".0125", ".025"], ylim=(-.035, .85),
                   yticks=[0, .4, .8], yticklabels=["0", "0.4", "0.8"],
                   xlabel="Physical time", ylabel="Right mass (%)")
        if max(series["open", m].max() for m in ("on", "fem")) > .85:
            raise ValueError("Open-tip detail would clip the displayed curves")
        detail.tick_params(length=2, pad=2.5)
        fig.savefig(data / (FIGURE + ".pdf"), metadata={"Title": "Visibility at an insulating baffle",
                                                       "CreationDate": None, "ModDate": None})
        fig.savefig(data / (FIGURE + ".png"), dpi=300, pil_kwargs={"optimize": True})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Direct solver and FEM CSV directory")
    parser.add_argument("--font", type=Path, required=True, help="Licensed Helvetica regular TTF")
    args = parser.parse_args()
    draw(args.data, args.font)
