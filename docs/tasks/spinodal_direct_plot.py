"""Render frozen-query direct-solver errors and representative phase differences."""

import argparse
import json
import subprocess
from pathlib import Path

import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
from PIL import Image

from docs.tasks.spinodal_direct_analysis import BAND, DEVELOPMENT, HELD_OUT, clearances, project, reconstruction
from docs.tasks.spinodal_direct_solve import read_fields, read_json
from scripts.render_channel_fem_comparison import style


REGIONS = {"all": "Whole domain", "inner": "Interior", "wall": "Wall band"}
LOOK = {
    "baseline": ("0.11 / 0.035", "#E64B35"),
    "d110_h019": ("0.11 / 0.019", "#4DBBD5"),
    "d060_h019": ("0.06 / 0.019", "#00A087"),
    "d060_h014": ("0.06 / 0.014", "#3C5488"),
    "d040_h014": ("0.04 / 0.014", "#7E6148"),
    "d040_h010": ("0.04 / 0.010", "#8491B4"),
}


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"), dpi=360)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def curves(data, indices, settings, path, field, per_region=True):
    rows = tuple(REGIONS) if per_region else ("all",)
    ncols = len(indices) if per_region else 3
    nrows = len(rows) if per_region else 2
    fig, grid = plt.subplots(nrows, ncols, sharex=True, sharey="row" if per_region else True,
                            figsize=(170/25.4, (105 if per_region else 75)/25.4), squeeze=False)
    t = np.asarray(data["time"])[1 if field == "mu" else 0:]
    for i, index in enumerate(indices):
        case = data["cases"][str(index)]
        for j, region in enumerate(rows):
            ax = grid[j, i] if per_region else grid.flat[i]
            for tag in settings:
                _, color = LOOK[tag]
                values = case["evaluations"][tag]["area"][region][field]["by_time"]
                ax.plot(t, 100*np.asarray(values), color=color, lw=.9, marker="o", ms=2.2)
            if not per_region or j == 0:
                ax.set_title(str(index))
            if (per_region and i == 0) or (not per_region and i % ncols == 0):
                text = "Phase error (%)" if field == "phi" else "Chemical error (%)"
                ax.set_ylabel(f"{REGIONS[region]}\n{text}" if per_region else text)
            ax.set_xticks(t)
    for ax in grid.flat:
        ax.set_ylim(bottom=0)
        if any(np.max(line.get_ydata()) > ax.get_ylim()[1] for line in ax.lines):
            raise ValueError("A shared axis clips a measured error peak")
    for ax in grid[-1]:
        ax.set_xlabel("Physical time")
    handles = [Line2D([0], [0], color=LOOK[key][1], label=LOOK[key][0], lw=.9, marker="o", ms=2.2)
               for key in settings]
    fig.legend(handles=handles, loc="upper center", ncol=len(settings), title=r"$\delta$ / nominal $h$",
               title_fontsize=6, columnspacing=1.2, handlelength=1.4)
    fig.subplots_adjust(left=.12, right=.985, bottom=.12, top=.83, hspace=.45, wspace=.18)
    save(fig, path)


def phase_maps(data, candidate, path):
    spec = data["specification"]
    geometry = spec["geometry"]
    mapping = {}
    for index in DEVELOPMENT:
        case = data["cases"][str(index)]
        baseline = read_fields(Path(case["sources"]["baseline"]),
                               ("mesh_points", "mesh_cells", "points", "phi", "holes"))
        fem = read_fields(Path(case["sources"]["local_fem"]), ("points", "phi"))
        np.testing.assert_array_equal(fem["points"], baseline["points"])
        chosen = read_fields(Path(case["evaluations"][candidate]["field_path"]), ("points", "phi"))
        candidate_phi = project(chosen["phi"], reconstruction(chosen["points"], fem["points"], baseline["holes"]))
        clearance = np.minimum(*clearances(fem["points"], baseline["holes"], geometry))
        mapping[index] = dict(
            polygons=baseline["mesh_points"][baseline["mesh_cells"]],
            holes=baseline["holes"], wall=clearance <= BAND,
            difference=[baseline["phi"][-1]-fem["phi"][-1], candidate_phi[-1]-fem["phi"][-1]],
        )
    magnitude = max(np.max(np.abs(diff)) for fields in mapping.values() for diff in fields["difference"])
    limit = np.ceil(10*magnitude)/10
    cmap = LinearSegmentedColormap.from_list("signed", ["#3C5488", "#F7F7F7", "#E64B35"])
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(2, 4, figsize=(170/25.4, 87/25.4))
    for row, index in enumerate(DEVELOPMENT):
        fields = mapping[index]
        center = geometry["center"]
        a, b = geometry["axes"]
        for col, ax in enumerate(axes[row]):
            mask = fields["wall"] if col >= 2 else ~fields["wall"]
            collection = PolyCollection(fields["polygons"][mask], cmap=cmap, norm=norm,
                                        edgecolors="face", linewidths=.07, rasterized=True)
            collection.set_array(fields["difference"][col % 2][mask])
            ax.add_collection(collection)
            ax.add_patch(Ellipse(center, 2*a, 2*b, fill=False, linewidth=.5, edgecolor="#333333"))
            for x, y, radius in fields["holes"]:
                ax.add_patch(Circle((x, y), radius, fill=False, linewidth=.5, edgecolor="#333333"))
            ax.set(xlim=(center[0]-a-.015, center[0]+a+.015),
                   ylim=(center[1]-b-.015, center[1]+b+.015), aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if row == 0:
                region = "Wall band" if col >= 2 else "Interior"
                setting = "Baseline" if col % 2 == 0 else "Candidate"
                ax.set_title(f"{region}\n{setting}")
            if col == 0:
                ax.text(-.03, .5, str(index), rotation=90, va="center", ha="center",
                        transform=ax.transAxes, fontsize=7)
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                           cax=fig.add_axes([.3, .12, .4, .022]), orientation="horizontal",
                           ticks=np.linspace(-limit, limit, 5))
    colorbar.set_label(r"$\phi$ (nonlocal) - $\phi$ (FEM)", labelpad=1)
    fig.suptitle(f"Signed phase error at t = {data['time'][-1]:g}", fontsize=7)
    fig.subplots_adjust(left=.05, right=.99, bottom=.21, top=.80, wspace=.08, hspace=.13)
    save(fig, path)
    return float(limit)


def audit_pdf(path, font, poppler_dir):
    embedded = subprocess.check_output([str(poppler_dir/"pdffonts"), str(path)], text=True)
    text = subprocess.check_output([str(poppler_dir/"pdftotext"), str(path), "-"], text=True)
    if "Helvetica" not in embedded or "Type 3" in embedded or not text.strip():
        raise ValueError(f"Missing embedded Helvetica or extractable text: {path}")
    with fitz.open(path) as document:
        page = document[0]
        np.testing.assert_allclose(page.rect.width, 170*72/25.4, atol=1e-4)
        spans = [span for block in page.get_text("dict")["blocks"] if block["type"] == 0
                 for line in block["lines"] for span in line["spans"]]
        if not spans or any(not (4.99 <= span["size"] <= 7.01
                                  and page.rect.contains(fitz.Rect(span["bbox"]))) for span in spans):
            raise ValueError(f"Unreadable or out-of-page text: {path}")
        for row in page.get_fonts(full=True):
            if row[2] not in ("TrueType", "Type0") or not document.extract_font(row[0])[3]:
                raise ValueError(f"Missing embedded TrueType font: {row}")
        edit = fitz.open(stream=document.tobytes(), filetype="pdf")
        is_map = "Signed phase error" in text
        probe = "Signed phase error" if is_map else "Physical time"
        matches = edit[0].search_for(probe)
        formula_glyph = "ϕ" if is_map else "δ"
        formula = edit[0].search_for(formula_glyph)
        if not matches or not formula:
            raise ValueError(f"Missing text or formula label: {path}")
        edit[0].add_redact_annot(matches[0], fill=(1, 1, 1))
        edit[0].apply_redactions(images=0, graphics=0)
        edit[0].insert_text((22, 12), "Edited axis label", fontsize=6,
                            fontname="audit_helvetica", fontfile=str(font))
        edit[0].add_redact_annot(formula[0], fill=(1, 1, 1))
        edit[0].apply_redactions(images=0, graphics=0)
        math_font = str(Path(mpl.get_data_path())/"fonts/ttf/DejaVuSans.ttf")
        edit[0].insert_text((112, 12), "φ / δ", fontsize=6,
                            fontname="audit_math", fontfile=math_font)
        if "Edited axis label" not in edit[0].get_text() or "φ / δ" not in edit[0].get_text():
            raise ValueError(f"Cannot edit text/formula in a PDF audit copy: {path}")
        edit.close()
        with Image.open(path.with_suffix(".png")) as png:
            dimensions = png.size
        return dict(size_mm=[page.rect.width*25.4/72, page.rect.height*25.4/72],
                    png_pixels=dimensions, font_sizes_pt=sorted({round(span["size"], 3) for span in spans}),
                    pdffonts=embedded, editable_text_and_formula_probe="passed",
                    raster_layers=len(page.get_images()))


def run(args):
    data = read_json(args.results)
    args.output.mkdir(exist_ok=False)
    font = args.font.resolve(strict=True)
    settings = tuple(tag for tag in LOOK if tag in data["cases"][str(DEVELOPMENT[0])]["evaluations"])
    settings_held = ("baseline", args.candidate)
    with mpl.rc_context(style(font)):
        curves(data, DEVELOPMENT, settings, args.output/"development_phase", "phi")
        curves(data, DEVELOPMENT, settings, args.output/"development_chemical_positive", "mu")
        curves(data, HELD_OUT, settings_held, args.output/"held_out_phase", "phi", per_region=False)
        limit = phase_maps(data, args.candidate, args.output/"development_phase_maps")
    audits = {path.name: audit_pdf(path, font, args.poppler_dir)
              for path in sorted(args.output.glob("*.pdf"))}
    provenance = dict(pdf_audits=audits, results=str(args.results), time=data["time"], development=DEVELOPMENT, held_out=HELD_OUT,
        font=str(font), math_font="Matplotlib DejaVu Sans", matplotlib=mpl.__version__,
        metric="Physical centroid area weighted relative L2 at each actual saved time; mu excludes t=0",
        fields="Signed raw per-cell differences evaluated at original triangle centroids; no display interpolation",
        region_band=BAND, map_time=data["time"][-1], color_limit=[-limit, limit], styles=LOOK,
        outputs=sorted(str(path) for path in args.output.iterdir()))
    (args.output / "figures.json").write_text(json.dumps(provenance, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--poppler-dir", type=Path, required=True)
    parser.add_argument("--candidate", choices=tuple(LOOK), required=True)
    run(parser.parse_args())
