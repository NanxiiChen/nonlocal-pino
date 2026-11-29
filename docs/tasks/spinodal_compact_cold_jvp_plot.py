"""Plot measured native cold-start checks against training wall time."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

from docs.tasks.spinodal_direct_analysis import DEVELOPMENT
from docs.tasks.spinodal_spatial_jvp_figures import COLORS, audit_pdf, plt, save, style


def render(history, font, pdffonts, output):
    rows = [json.loads(line) for line in history.read_text().splitlines()]
    hours = np.array([row["seconds"] for row in rows]) / 3600
    errors = np.array([[row["native"][str(i)] for i in DEVELOPMENT] + [row["native_mean"]]
                       for row in rows])
    steps = [row["step"] for row in rows]
    if steps != list(range(0,steps[-1]+1,1000)) or np.any(np.diff(hours) <= 0) or np.any(errors <= 0):
        raise ValueError("Plot requires measured, ordered development checkpoints")
    font = font.resolve(strict=True)
    output.mkdir(exist_ok=False)
    label = "Elapsed training time (h)"
    path = output / "native-cold-convergence"
    with mpl.rc_context(style(font)):
        fig, ax = plt.subplots(figsize=(85/25.4, 57/25.4))
        for color,caption,series in zip(COLORS, (*map(str, DEVELOPMENT),"Mean"), errors.T):
            ax.plot(hours, series, label=caption, color=color, lw=.85, marker="o", ms=1.5)
        ax.set(yscale="log", xlabel=label, ylabel="Native rel. L² error")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,2,5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="upper right")
        fig.subplots_adjust(left=.20, right=.97, bottom=.20, top=.96)
        save(fig, path)
    inspection = audit_pdf(path.with_suffix(".pdf"),pdffonts,width_mm=85,text_probe=label)
    details = dict(history=str(history), steps=steps, measured_hours=hours.tolist(), font=str(font),
                   measure="Area-weighted native phase relative L2 per geometry",
                   display="Observed values at the prescribed audit steps", pdf=inspection)
    (output/"figure.json").write_text(json.dumps(details,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history","font","pdffonts","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    options = parser.parse_args()
    render(options.history,options.font,options.pdffonts,options.output)
