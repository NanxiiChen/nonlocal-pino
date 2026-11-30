"""Assemble three editable main figures with manuscript captions."""
import argparse
import json
from pathlib import Path

import fitz


def assemble(output, font):
    coverage = json.loads((output / "flux_summary.json").read_text())
    n, total = len(coverage["passed_ids"]), coverage["total_test_ids"]
    contacts = coverage["method_means"]
    particle_count = n * coverage["particles_per_case"]
    figures = [
        ("ceramic_errors64.pdf", "Figure 1. Phase and concentration errors for all 64 test geometries.",
         "Each ID pairs the three final 20,000-update PINOs with the same independent local FEM solution. "
         "Each percentage is the separate relative L2 norm for one channel over all fitted nodes and 11 "
         "saved times (0 to 350 s), with equal node and time weights. The markers retain every test ID."),
        ("ceramic_fronts24.pdf", "Figure 2. Terminal corrosion fronts for 24 of the 64 test geometries.",
         "The solid and dash-dot curves are the Nonlocal PINO and independent local FEM phase = 0.5 "
         "fronts at 350 s. Gray regions mark the six inert particles. Before reading prediction errors, "
         "we sorted cases by minimum fitted particle surface gap (ties by test ID), formed four strata "
         "of 16, sorted IDs within each stratum, and took ranks 1, 4, 7, 10, 13 and 16. All panels "
         "show the same 50 by 30 micrometre domain."),
        ("particle-wall-flux.pdf", f"Figure 3. Particle-wall flux reconstruction passed on {n} of {total} test geometries.",
         "Each marker pools the squared one-sided normal flux over all six particle boundaries by arclength "
         "and equally over ten positive times (35 to 350 s), then takes the square root. The wall and inward "
         "samples at 0.4 and 0.8 micrometres use the same fitted mesh for each model and FEM. Flux is "
         f"shown in nm/s for normalized concentration. At the 11 saved times, local AD reached "
         f"{contacts['local_ad']['contacts']} of the {particle_count} particles, compared with "
         f"{contacts['local_FEM']['contacts']} for the independent FEM."),
    ]
    with fitz.open() as dest:
        for name, title, caption in figures:
            with fitz.open(output/name) as source:
                area = source[0].rect
                page = dest.new_page(width=area.width, height=area.height+64)
                page.show_pdf_page(area, source, 0)
                for txt, y, size in ((title, area.height+4, 7), (caption, area.height+16, 6.6)):
                    room = fitz.Rect(10, y, area.width-10, page.rect.height-3)
                    free = page.insert_textbox(room, txt, fontname="CaptionHelvetica", fontfile=str(font),
                                               fontsize=size, lineheight=1.28)
                    if free < 0:
                        raise ValueError(f"Caption clipped on {name}")
        dest.set_metadata({"title": "Ceramic corrosion | 64 paired independent local FEM test geometries"})
        dest.subset_fonts()
        dest.save(output/"ceramic-main.pdf", deflate=True, garbage=4)
    with fitz.open(output/"ceramic-main.pdf") as book:
        for page, (_, title, _) in zip(book, figures, strict=True):
            if not page.search_for(title) or page.get_images():
                raise ValueError("Missing editable caption or vector figure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.output, args.font)
