"""Plot each test ID at the final checkpoints, with all methods paired by ID."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import fitz
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import FONT, PDFFONTS, style
from scripts.ceramic_full64_fields import IDS, METHODS


WIDTH, HEIGHT = 170, 93
SYMBOLS = (("Nonlocal PINO", "#E64B35", "o"), ("FEM-PINO", "#00A087", "s"),
           ("Local AD PINO", "#4DBBD5", "^"))
CHANNELS = (("phi_relative_l2_pct", "(a)  Phase field"),
            ("concentration_relative_l2_pct", "(b)  Concentration"))


def draw(directory):
    with (directory / "case_errors.csv").open() as src:
        table = list(csv.DictReader(src))
    rows = {(r["method"], int(r["test_id"])): r for r in table}
    if len(table) != 192 or set(rows) != {(method, i) for method in METHODS for i in IDS}:
        raise ValueError("Expected one paired observation per test ID and method")
    values = np.array([[[float(rows[method, i][channel]) for i in IDS] for method in METHODS]
                       for channel, _ in CHANNELS])
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Log-scale relative L2 error must be finite and positive")
    base = directory / "ceramic_errors64"
    with plt.rc_context(style()):
        fig, axes = plt.subplots(2, 2, figsize=np.array((WIDTH, HEIGHT))/25.4,
                                 sharey=True, sharex="col")
        fig.subplots_adjust(left=.083, right=.99, bottom=.14, top=.83, wspace=.045, hspace=.4)
        legend_handles = []
        for row, (_, label) in enumerate(CHANNELS):
            axes[row, 0].set_title(label, fontsize=7, loc="left", pad=4)
            for col in range(2):
                ax = axes[row, col]
                ids = np.arange(32*col, 32*(1+col))
                for pos, (name, color, marker) in enumerate(SYMBOLS):
                    xv = ids + (pos-1)*.22
                    artist = ax.scatter(xv, values[row, pos, ids], s=8, marker=marker,
                                        facecolor=color, edgecolor="#272727", linewidth=.18,
                                        label=name, zorder=3)
                    np.testing.assert_array_equal(artist.get_offsets()[:, 1], values[row, pos, ids])
                    if row == 0 and col == 0:
                        legend_handles.append(artist)
                ax.set_yscale("log")
                ax.set_xlim(ids[0]-.68, ids[-1]+.68)
                ax.set_xticks(ids, labels=[f"{i:02d}" for i in ids], rotation=90, fontsize=5)
                ax.tick_params(axis="x", length=1.8, pad=2)
                ax.tick_params(axis="y", length=2, pad=2)
                ax.spines[["right", "top"]].set_visible(False)
                ax.grid(visible=True, axis="y", color="#D3D3D3", linewidth=.4)
                ax.tick_params(axis="x", labelbottom=row == 1)
                if col == 1:
                    ax.spines["left"].set_visible(False)
                    ax.tick_params(axis="y", left=False)
        axes[0, 0].margins(y=.12)
        axes[0, 0].yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30, 40]))
        axes[0, 0].yaxis.set_major_formatter(ScalarFormatter())
        axes[0, 0].yaxis.set_minor_locator(NullLocator())
        axes[0, 0].yaxis.set_minor_formatter(NullFormatter())
        fig.text(.013, .485, "Relative L2 error (%)", rotation=90, ha="left", va="center", fontsize=7)
        fig.text(.535, .018, "Test geometry ID", ha="center", va="bottom", fontsize=7)
        fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(.53, .997),
                   ncol=3, handletextpad=.3, columnspacing=1.8, markerscale=1.2)
        fig.canvas.draw()
        for label in fig.findobj(Text):
            if label.get_visible() and label.get_text():
                label.set_fontproperties(font_manager.FontProperties(fname=FONT, size=label.get_fontsize()))
        fig.savefig(base.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(base.with_suffix(".png"), dpi=300)
        plt.close(fig)

    pdf = base.with_suffix(".pdf")
    with fitz.open(pdf) as document:
        page = document[0]
        np.testing.assert_allclose([page.rect.width, page.rect.height], np.array((WIDTH, HEIGHT))*72/25.4,
                                   atol=.02, rtol=0)
        for word in ("Phase field", "Concentration", "Nonlocal PINO", "FEM-PINO", "Local AD PINO",
                     "Relative L2 error (%)", "Test geometry ID", *[f"{i:02d}" for i in IDS]):
            if not page.search_for(word):
                raise ValueError(f"Missing editable plot label: {word}")
        if page.get_images():
            raise ValueError("The error plot must remain vector artwork")
        spans = [span for block in page.get_text("dict")["blocks"] for line in block["lines"]
                 for span in line["spans"]]
        if any("Helvetica" not in s["font"] or not 4.999 < s["size"] < 7.001 for s in spans):
            raise ValueError("Unexpected output fonts or label size")
        box = page.search_for("Test geometry ID")[0]
        page.add_redact_annot(box, fill=(1, 1, 1))
        page.apply_redactions(graphics=0)
        page.insert_text((box.x0, box.y1 - 1), "Geometry", fontsize=7)
        if not page.search_for("Geometry") or page.search_for("Test geometry ID"):
            raise ValueError("Label editing on PDF copy failed")
    fonts = subprocess.check_output([str(PDFFONTS), str(pdf)], text=True)
    entries = fonts.splitlines()[2:]
    if not entries or any("Helvetica" not in e or "TrueType" not in e or
                          "yes yes yes" not in e for e in entries):
        raise ValueError(f"Unexpected embedded font list: {fonts}")
    caption = ("All 64 independent local FEM test geometries at the final 20,000-update checkpoints. "
               "Each ID has three symbols for each channel. Values are the relative Euclidean error "
               "over all 11 saved times and common FEM nodes, in percent. The vertical scale is logarithmic. "
               "IDs increase from left to right across the two columns. Symbols have small horizontal "
               "offsets for legibility.")
    receipt = dict(caption=caption, test_ids=IDS, checkpoint_step=20000,
                   channels=[k for k, _ in CHANNELS], methods=list(METHODS),
                   plotted_points=int(values.size), source="case_errors.csv",
                   paper_mm=[WIDTH, HEIGHT], yscale="log", font_ttf=str(FONT),
                   fonts_check=fonts, pdf_label_edit_checked=True,
                   matplotlib=matplotlib.__version__, numpy=np.__version__)
    (directory / "error_figure.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    draw(parser.parse_args().output)
