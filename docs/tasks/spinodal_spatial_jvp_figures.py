"""Plot the direct-solver controls and sealed spatial JVP comparison."""

import argparse
import json
from pathlib import Path
import subprocess

import fitz
import matplotlib as mpl
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
import numpy as np

from docs.tasks.spinodal_direct_analysis import (
    BAND, DEVELOPMENT, HELD_OUT, clearances, project, reconstruction, regions,
)
from docs.tasks.spinodal_direct_plot import plt, save, style
from docs.tasks.spinodal_direct_solve import read_fields, read_json


REGIONS = {"all":"Whole domain", "inner":"Interior", "wall":"Wall band"}
COLORS = ("#E64B35", "#4DBBD5", "#00A087", "#3C5488")
MAP_INDICES = (1026, 1028)


def handles(labels):
    return [Line2D([0], [0], color=color, label=label, lw=.85)
            for color,label in zip(COLORS, labels)]


def direct_time(data, prior, folder):
    times = np.asarray(data["time"])
    fig, axes = plt.subplots(2, 3, figsize=(170/25.4, 81/25.4), sharex=True, sharey="row")
    for row,(field,start) in enumerate((("phi",0), ("mu",1))):
        for col,(region,title) in enumerate(REGIONS.items()):
            ax = axes[row,col]
            for index,marker in zip(DEVELOPMENT, ("o", "s"), strict=True):
                old = prior["cases"][str(index)]["evaluations"]["baseline"]["area"]
                compact = data["cases"][str(index)]["compact_area"]
                for color,values in zip(COLORS, (old, compact)):
                    ax.plot(times[start:], values[region][field]["by_time"],
                            color=color, lw=.85, marker=marker, ms=2.5)
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel("Phase rel. L² error" if row == 0 else "Chemical rel. L² error")
            ax.set_xticks(times)
    for ax in axes[1]:
        ax.set_xlabel("Physical time")
    legend = handles(("Historical graph", "Compact graph"))
    legend.extend(Line2D([0], [0], label=str(index), color="#333333", marker=marker, ms=2.5, ls="")
                  for index,marker in zip(DEVELOPMENT, ("o", "s"), strict=True))
    fig.legend(handles=legend, loc="upper center", ncol=4)
    fig.subplots_adjust(left=.108, right=.98, top=.81, bottom=.15, wspace=.15, hspace=.24)
    save(fig, folder/"direct-regional-time")


def pino_time(data, times, folder):
    labels = ("matched-historical", "matched-cartesian", "selected-cartesian")
    if "long-cartesian" in data["runs"]:
        labels += ("long-cartesian",)
    reports = [read_json(Path(data["runs"][key]["report"])) for key in labels]
    fig, axes = plt.subplots(2, 3, figsize=(170/25.4, 81/25.4), sharex=True, sharey=True)
    for pos,(ax,index) in enumerate(zip(axes.flat, HELD_OUT, strict=True)):
        ax.set_title(str(index))
        for color,report in zip(COLORS[:len(reports)], reports, strict=True):
            row = next(r for r in report["rows"] if r["index"] == index)
            ax.plot(times, row["fem"]["by_time"], color=color, lw=.85, marker="o", ms=2.5)
        if pos % 3 == 0:
            ax.set_ylabel("Phase rel. L² error")
        if pos >= 3:
            ax.set_xlabel("Physical time")
        ax.set_xticks(times)
    captions = ["Historical, +2k"] + [f"Compact, +{(data['runs'][key]['step']-50000)/1000:g}k" for key in labels[1:]]
    fig.legend(handles=handles(captions), loc="upper center", ncol=len(captions))
    fig.subplots_adjust(left=.108, right=.98, top=.81, bottom=.15, wspace=.15, hspace=.39)
    save(fig, folder/"pino-heldout-time")


def difference_maps(direct, prior, folder, data=None):
    geometry = prior["specification"]["geometry"]
    plotted = {}
    for index in MAP_INDICES:
        source = Path(prior["cases"][str(index)]["sources"]["baseline"])
        mesh = read_fields(source, ("mesh_points", "mesh_cells", "points", "holes", "phi"))
        case = direct["cases"][str(index)]
        fem = read_fields(Path(case["fem_path"]), ("phi", "points", "holes"))
        np.testing.assert_array_equal(fem["points"], mesh["points"])
        if data is None:
            saved = read_fields(Path(case["field_path"]), ("phi", "points", "holes"))
            transfer = reconstruction(saved["points"], fem["points"], fem["holes"])
            predictions = (mesh["phi"][-1], project(saved["phi"][-1:], transfer)[0])
        else:
            predictions = []
            graph_run = "long-cartesian" if "long-cartesian" in data["runs"] else "selected-cartesian"
            for key in ("matched-historical", graph_run):
                folder_run = Path(data["runs"][key]["report"]).parent
                saved = read_fields(folder_run/f"prediction-{index}.npz", ("phi", "points"))
                np.testing.assert_array_equal(saved["points"], fem["points"])
                predictions.append(saved["phi"][-1])
        differences = [prediction-fem["phi"][-1] for prediction in predictions]
        masks = regions(*clearances(mesh["points"], mesh["holes"], geometry))
        plotted[index] = (mesh["mesh_points"][mesh["mesh_cells"]], mesh["holes"], masks, differences)

    amplitude = max(np.max(np.abs(diff)) for _,_,_,values in plotted.values() for diff in values)
    limit = np.ceil(amplitude*10)/10
    cmap = LinearSegmentedColormap.from_list("signed_phase_error", ["#3C5488", "#F7F7F7", "#E64B35"])
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(2, 4, figsize=(170/25.4, 82/25.4))
    cx, cy = geometry["center"]
    a, b = geometry["axes"]
    for row,index in enumerate(MAP_INDICES):
        polygons, holes, masks, differences = plotted[index]
        for col,ax in enumerate(axes[row]):
            region = "inner" if col < 2 else "wall"
            mask = masks[region]
            collection = PolyCollection(polygons[mask], cmap=cmap, norm=norm, edgecolors="face", linewidths=.06)
            collection.set_array(differences[col % 2][mask])
            ax.add_collection(collection)
            ax.add_patch(Ellipse((cx,cy), 2*a, 2*b, fill=False, linewidth=.5, edgecolor="#333333"))
            for x,y,radius in holes:
                ax.add_patch(Circle((x,y), radius, fill=False, linewidth=.5, edgecolor="#333333"))
            ax.set(xlim=(cx-a-.015,cx+a+.015), ylim=(cy-b-.015,cy+b+.015), aspect="equal")
            ax.set_axis_off()
            if row == 0:
                method = "Historical" if col % 2 == 0 else "Compact"
                ax.set_title(f"{REGIONS[region]}\n{method}")
            if col == 0:
                ax.text(-.04, .5, str(index), rotation=90, va="center", ha="center", transform=ax.transAxes)
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),
                           cax=fig.add_axes([.3,.12,.4,.023]), orientation="horizontal",
                           ticks=np.linspace(-limit,limit,5))
    colorbar.solids.set_rasterized(False)
    colorbar.set_label("Signed phase error", labelpad=1)
    fig.suptitle(f"Physical time {direct['time'][-1]:g}", fontsize=7)
    fig.subplots_adjust(left=.06, right=.99, top=.77, bottom=.23, wspace=.08, hspace=.13)
    save(fig, folder/("direct-regional-differences" if data is None else "pino-regional-differences"))
    return float(limit)


def audit_pdf(path, pdffonts, *, width_mm=170, text_probe="Physical time"):
    inventory = subprocess.check_output([str(pdffonts), str(path)], text=True)
    if "Helvetica" not in inventory or "Type 3" in inventory:
        raise ValueError(f"Unexpected fonts in {path}")
    with fitz.open(path) as document:
        page = document[0]
        np.testing.assert_allclose(page.rect.width, width_mm*72/25.4, atol=1e-4)
        spans = [span for block in page.get_text("dict")["blocks"] if block["type"] == 0
                 for line in block["lines"] for span in line["spans"]]
        if (not spans or page.get_images() or not page.search_for(text_probe)
                or any(not (4.99 <= s["size"] <= 7.01 and page.rect.contains(fitz.Rect(s["bbox"])))
                       for s in spans)):
            raise ValueError(f"Uneditable or out-of-range figure text in {path}")
        for entry in page.get_fonts():
            if entry[2] not in ("TrueType", "Type0") or not document.extract_font(entry[0])[3]:
                raise ValueError(f"Missing embedded TrueType font in {path}")
    return dict(fonts=inventory, point_sizes=sorted({round(s["size"],3) for s in spans}), vector=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("direct", "prior", "font", "pdffonts", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    direct, prior = read_json(args.direct), read_json(args.prior)
    args.output.mkdir(exist_ok=False)
    font = args.font.resolve(strict=True)
    with mpl.rc_context(style(font)):
        direct_time(direct, prior, args.output)
        limits = {"direct":difference_maps(direct, prior, args.output)}
        if args.results:
            result = read_json(args.results)
            pino_time(result, direct["time"], args.output)
            limits["pino"] = difference_maps(direct, prior, args.output, result)
    metadata = dict(font=str(font), direct=str(args.direct), results=str(args.results), time=direct["time"],
                    wall_band=BAND, map_indices=MAP_INDICES, map_color_limits=limits,
                    pdf={p.name:audit_pdf(p,args.pdffonts) for p in sorted(args.output.glob("*.pdf"))})
    (args.output/"figures.json").write_text(json.dumps(metadata, indent=2)+"\n")
