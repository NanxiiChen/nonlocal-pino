"""Render the paired ceramic fields and signed nodal errors, one test ID per page."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.tri import Triangulation
import numpy as np

from scripts.render_particle_corrosion_main_figure import hole_edges


METHODS = ("nonlocal_replay", "fem_weak", "local_ad")
LABELS = ("Independent FEM", "Nonlocal PINO", "FEM-PINO", "Local AD")
COLUMNS = ("Phase", "Concentration", "Phase error", "Concentration error")
PALETTES = ("viridis", "viridis", "RdBu_r", "RdBu_r")
SIZE_MM = (170, 136)
EXTENT_UM = (0., 50., 0., 30.)
TIME_S = np.arange(11) * 35.
CERAMIC = "#ddd9cc"
PIXELS = (435, 261)


def read_terminal(case):
    with np.load(case["reference"], allow_pickle=False) as ref:
        nodes = ref["points"]
        cells = ref["triangles"]
        times = ref["times"]
        np.testing.assert_allclose(ref["physical_time"], TIME_S, rtol=0, atol=1e-10)
        np.testing.assert_allclose(times, TIME_S/350, rtol=0, atol=1e-12)
        target = ref["fields"]
        if target.shape != (11, len(nodes), 2):
            raise ValueError(f"Unexpected field dimensions in {case['reference']}")
        target = target[-1].astype(np.float64)
    np.testing.assert_allclose(nodes.min(axis=0), [0, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(nodes.max(axis=0), [1, .6], rtol=0, atol=1e-12)
    if cells.ndim != 2 or cells.shape[1] != 3 or cells.min() < 0 or cells.max() >= len(nodes):
        raise ValueError(f"Invalid fitted triangles for {case['test_id']}")
    # Row zero has only two physical fields. Each further row has fields and signed errors.
    rows = [target]
    for method in METHODS:
        with np.load(case["predictions"][method], allow_pickle=False) as prediction:
            np.testing.assert_array_equal(prediction["points"], nodes)
            np.testing.assert_array_equal(prediction["times"], times)
            values = prediction["prediction"]
            if values.shape != (11, len(nodes), 2):
                raise ValueError(f"Unexpected {method} shape for ID {case['test_id']}")
            terminal = values[-1].astype(np.float64)
        rows.append(np.column_stack((terminal, terminal-target)))
    if not all(np.isfinite(row).all() for row in rows):
        raise ValueError(f"Nonfinite fields in ID {case['test_id']}")
    return dict(test_id=case["test_id"], nodes_um=nodes*50., cells=cells, rows=rows)


def global_limits(cases):
    low, high = np.full(4, np.inf), np.full(4, -np.inf)
    for case in cases:
        for row in case["rows"]:
            n = row.shape[1]
            low[:n] = np.minimum(low[:n], row.min(axis=0))
            high[:n] = np.maximum(high[:n], row.max(axis=0))
    limits = []
    for col in range(4):
        if col < 2:
            bounds = (np.floor(low[col]*20)/20, np.ceil(high[col]*20)/20)
        else:
            bound = max(abs(low[col]), abs(high[col]))
            step = 10**(np.floor(np.log10(bound))-1) if bound else 1.
            bound = np.ceil(bound / step) * step
            bounds = (-bound, bound)
        if bounds[1] <= bounds[0]:
            raise ValueError(f"Empty display range in {COLUMNS[col]}")
        limits.append(bounds)
    return limits, np.stack((low, high), axis=1)


def raster_geometry(nodes, cells):
    """Barycentric evaluation within the original triangle containing each pixel centre."""
    tri = Triangulation(*nodes.T, triangles=cells)
    nx, ny = PIXELS
    x, y = np.meshgrid((np.arange(nx)+.5)*50/nx, (np.arange(ny)+.5)*30/ny)
    location = tri.get_trifinder()(x, y)
    inside = location >= 0
    vertices = tri.triangles[location[inside]]
    a, b, c = nodes[vertices].transpose(1, 0, 2)
    u, v = b-a, c-a
    d = np.column_stack((x[inside], y[inside]))-a
    det = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
    wb = (d[:, 0]*v[:, 1] - d[:, 1]*v[:, 0])/det
    wc = (u[:, 0]*d[:, 1] - u[:, 1]*d[:, 0])/det
    weights = np.column_stack((1-wb-wc, wb, wc))
    if not np.all(np.isfinite(weights)) or np.min(weights) < -1e-8 or np.max(weights) > 1+1e-8:
        raise ArithmeticError("A display pixel lies outside its assigned fitted triangle")
    # Verify that pixel coordinates themselves are reproduced by interpolation.
    np.testing.assert_allclose(np.einsum("nk,nkd->nd", weights, nodes[vertices]),
                               np.column_stack((x[inside], y[inside])), rtol=0, atol=5e-12)
    edges = hole_edges(nodes, cells, [50., 30.], expected_holes=6)
    return inside, vertices, weights, edges


def field_image(values, inside, vertices, weights):
    data = np.full(inside.shape, np.nan)
    data[inside] = np.einsum("ij,ij->i", weights, values[vertices])
    return data


def font_style(font):
    path = font.resolve(strict=True)
    font_manager.fontManager.addfont(str(path))
    face = font_manager.FontProperties(fname=str(path)).get_name()
    resolved = Path(font_manager.findfont(face, fallback_to_default=False)).resolve()
    if face != "Helvetica" or resolved != path:
        raise ValueError(f"Unexpected font resolution: {face}, {resolved}")
    return {"font.family": face, "font.size": 6, "axes.labelsize": 6,
            "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "axes.linewidth": .45,
            "text.color": "#222222", "axes.edgecolor": "#444444", "xtick.color": "#222222",
            "ytick.color": "#222222", "xtick.direction": "in", "ytick.direction": "in",
            "xtick.major.width": .4, "ytick.major.width": .4, "pdf.fonttype": 42,
            "ps.fonttype": 42, "pdf.use14corefonts": False, "text.usetex": False,
            "mathtext.fontset": "dejavusans", "mathtext.fallback": None}


def page_figure(case, page, limits):
    fig = plt.figure(figsize=np.array(SIZE_MM)/25.4)
    width, height = SIZE_MM
    xpos = (14., 52., 90., 128.)
    ypos = (96., 70., 44., 18.)
    w, h = 34., 20.4
    inside, vertices, weights, edges = raster_geometry(case["nodes_um"], case["cells"])
    fig.text(14/width, 129/height, f"Test ID {case['test_id']:03d}", size=7)
    fig.text(162/width, 129/height, f"350 s     |     {page} / 64", ha="right", size=7)
    maps = [mpl.colormaps[name].with_extremes(bad=CERAMIC) for name in PALETTES]
    norms = [mpl.colors.Normalize(a, b) for a, b in limits]
    for col, name in enumerate(COLUMNS):
        fig.text((xpos[col]+w/2)/width, 119/height, name, size=7, ha="center")
        cax = fig.add_axes((xpos[col]/width, 6.5/height, w/width, 1.6/height))
        lo, hi = limits[col]
        ticks = (lo, 0., hi) if col >= 2 else (lo, (hi+lo)/2, hi)
        bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norms[col], cmap=maps[col]),
                           cax=cax, orientation="horizontal", ticks=ticks)
        bar.set_ticklabels([f"{val:.3g}".replace("-", "−") for val in ticks])
        tick_labels = bar.ax.get_xticklabels()
        tick_labels[0].set_ha("left")
        tick_labels[-1].set_ha("right")
        bar.ax.tick_params(length=1.6, pad=1.4)
        bar.outline.set_linewidth(.35)
    for row, values in enumerate(case["rows"]):
        fig.text(3.7/width, (ypos[row]+h/2)/height, LABELS[row], size=6.5,
                 rotation=90, ha="center", va="center")
        for col in range(values.shape[1]):
            ax = fig.add_axes((xpos[col]/width, ypos[row]/height, w/width, h/height))
            ax.imshow(field_image(values[:, col], inside, vertices, weights), origin="lower",
                      extent=EXTENT_UM, cmap=maps[col], norm=norms[col], interpolation="nearest")
            ax.add_collection(LineCollection(edges, colors="#5d594f", linewidths=.18,
                                             rasterized=True, antialiased=True))
            ax.set_aspect("equal")
            ax.set_ylim(30., 0.)
            if (row, col) == (3, 0):
                ax.set(xticks=[0,25,50], yticks=[0,15,30])
                ax.tick_params(length=2, pad=1.8)
            else:
                ax.set(xticks=[], yticks=[])
    key_x = xpos[2]/width
    fig.text(key_x, 110/height, "Signed error = prediction − independent FEM", fontsize=6.5)
    fig.text(key_x, 104/height, "Coordinates in µm. Depth increases downwards.", fontsize=6)
    fig.add_artist(mpl.patches.Rectangle((key_x, 98.1/height), 2.8/width, 2.8/height,
                                         facecolor=CERAMIC, edgecolor="#5d594f", lw=.3,
                                         transform=fig.transFigure))
    fig.text((xpos[2]+4.4)/width, 98.3/height, "Inert ceramic", fontsize=6)
    return fig, int(inside.sum()), len(edges)


def render(index, output, font):
    records = sorted(json.loads(index.read_text())["cases"], key=lambda row: row["test_id"])
    if [row["test_id"] for row in records] != list(range(64)):
        raise ValueError("The atlas requires the complete ordered 64-ID cohort")
    output.mkdir(parents=True, exist_ok=True)
    cases = [read_terminal(row) for row in records]
    limits, extrema = global_limits(cases)
    pages = []
    pdf = output/"ceramic-fields-64.pdf"
    with mpl.rc_context(font_style(font)), PdfPages(pdf, metadata={
        "Title": "Ceramic corrosion paired fields at 350 s | 64 independent FEM test geometries",
        "CreationDate": None, "ModDate": None}) as book:
        for n, case in enumerate(cases, 1):
            fig, valid_pixels, edges = page_figure(case, n, limits)
            book.savefig(fig, dpi=325)
            if n == 1:
                fig.savefig(output/"ceramic-fields-preview.png", dpi=300)
            plt.close(fig)
            pages.append(dict(page=n, test_id=case["test_id"], time_s=350,
                              fem_field_panels=2, predicted_field_panels=6, signed_error_panels=6,
                              material_nodes=len(case["nodes_um"]), fitted_triangles=len(case["cells"]),
                              field_pixels=valid_pixels, particle_boundary_edges=edges, particle_loops=6))
            if n%16 == 0:
                print(f"Rendered {n}/64", flush=True)
    with (output/"atlas-index.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pages[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pages)
    info = dict(pdf=pdf.name, preview="ceramic-fields-preview.png", index="atlas-index.csv",
                paired_fields_index=str(index.resolve()), input_index_sha256=sha256(index.read_bytes()).hexdigest(),
                test_ids=[row["test_id"] for row in records], common_time_s=350,
                domain_um=EXTENT_UM, depth_increases_downward=True, checkpoint_steps=20000, method_rows=LABELS,
                columns=COLUMNS, channel_units="dimensionless", raw_nodal_extrema=extrema.tolist(),
                fixed_column_limits=np.asarray(limits).tolist(), colormaps=PALETTES,
                signed_error="Prediction minus independent FEM on the same native node at final time.",
                display="Barycentric P1 interpolation inside each original FEM triangle. "
                        "Pixel centres outside all material triangles are masked. "
                        "Each of the six mesh boundary loops is outlined.",
                size_mm=SIZE_MM, field_pixels_xy=PIXELS, output_font=str(font.resolve()),
                matplotlib=mpl.__version__, numpy=np.__version__, pdf_sha256=sha256(pdf.read_bytes()).hexdigest())
    (output/"atlas-provenance.json").write_text(json.dumps(info, indent=2)+"\n")


def audit_pdf(index, output, font):
    """Read the actual PDF pages and check ID, placement, font and text editing."""
    import fitz

    pdf = output/"ceramic-fields-64.pdf"
    ids = sorted(row["test_id"] for row in json.loads(index.read_text())["cases"])
    if ids != list(range(64)):
        raise ValueError("Expected 64 original test IDs")
    mm = 72/25.4
    sizes, font_names, panel_count = set(), set(), 0
    with fitz.open(pdf) as doc:
        if len(doc) != len(ids):
            raise AssertionError("PDF page count differs from cohort size")
        for page, test_id in zip(doc, ids, strict=True):
            np.testing.assert_allclose([page.rect.width, page.rect.height],
                                       np.array(SIZE_MM)*mm, rtol=0, atol=1e-4)
            spans = [span for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]
                     for line in block["lines"] for span in line["spans"]]
            labels = [span["text"] for span in spans]
            for label in (f"Test ID {test_id:03d}", *LABELS, *COLUMNS):
                if labels.count(label) != 1:
                    raise AssertionError(f"PDF label {label} missing or duplicated at ID {test_id}")
            if not any("350 s" in s and f"{test_id+1} / 64" in s for s in labels):
                raise AssertionError(f"Time or page stamp missing for ID {test_id}")
            sizes.update(s["size"] for s in spans)
            for ref, _, _, name, *_ in page.get_fonts():
                if name not in font_names:
                    _, ext, _, content = doc.extract_font(ref)
                    if "Helvetica" not in name or ext != "ttf" or not content:
                        raise AssertionError(f"An unexpected or unembedded font was found: {name}, {ext}")
                    font_names.add(name)
            images = np.array([img["bbox"] for img in page.get_image_info()])
            for r, bottom in enumerate((96., 70., 44., 18.)):
                for col, left in enumerate((14., 52., 90., 128.)):
                    if r == 0 and col >= 2:
                        continue
                    target = mm*np.array([left, SIZE_MM[1]-bottom-20.4,
                                          left+34., SIZE_MM[1]-bottom])
                    if not np.any(np.max(np.abs(images-target), axis=1) < 1.):
                        raise AssertionError(f"Missing field layer for ID {test_id}, row {r}, column {col}")
                    panel_count += 1
        if not font_names or min(sizes) < 5. or max(sizes) > 7.01:
            raise AssertionError("Font audit failed")
        # Test a text edit on a one-page copy of the published PDF.
        with fitz.open() as scratch:
            scratch.insert_pdf(doc, from_page=0, to_page=0)
            page = scratch[0]
            edits = []
            for original, replacement in (("Test ID 000", "Test ID edit"), ("Phase error", "Phase delta")):
                hits = page.search_for(original)
                if len(hits) != 1:
                    raise AssertionError(f"Unexpected text match count for {original}")
                edits.append((hits[0], replacement))
                page.add_redact_annot(hits[0], fill=False)
            page.apply_redactions(images=0, graphics=0)
            for hit, replacement in edits:
                page.insert_text((hit.x0, hit.y1-1), replacement, fontsize=6,
                                 fontname="EditedHelvetica", fontfile=str(font))
            with fitz.open(stream=scratch.tobytes(), filetype="pdf") as edited:
                if any(replacement not in edited[0].get_text() for _, replacement in edits):
                    raise AssertionError("Edited PDF text could not be recovered")
    result = dict(pages=len(ids), ordered_ids=ids, each_at_time_s=350, map_layers_verified=panel_count,
                  embedded_fonts=sorted(font_names), text_sizes_pt=sorted(sizes),
                  roundtrip_text_edits=2, pdf_sha256=sha256(pdf.read_bytes()).hexdigest())
    (output/"atlas-audit.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--audit-pdf", action="store_true", help="Check existing PDF with PyMuPDF")
    args = parser.parse_args()
    if args.audit_pdf:
        audit_pdf(args.index, args.out, args.font)
    else:
        render(args.index, args.out, args.font)
