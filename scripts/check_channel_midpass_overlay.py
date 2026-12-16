"""Check the published t=4 channel panels against the frozen PINO and independent fine FEM.

Reads the delivered PDF's embedded RGB layers, panel frames and vector strokes.
Uses only saved arrays and PDF objects. No training, solver or figure renderer is called.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import fitz
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/pino-case-coverage"
DRAW_IDS = tuple(range(3, 27))
PHYSICAL_LINE_TOLERANCE = 5e-6


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def physical_segments(points, phase):
    """Cross each physical quadrilateral edge at zero by linear interpolation."""
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    nx, ny = phase.shape
    if not np.isfinite(phase).all() or points.shape != (nx, ny, 2):
        raise ValueError("Non-finite phase or mismatched physical grid")
    values = np.stack([phase[u:u + nx - 1, v:v + ny - 1] for u, v in corners], axis=-1)
    crossing_cells = np.argwhere((values.min(axis=-1) <= 0) & (values.max(axis=-1) >= 0))
    xy = []
    indices = {}
    segments = Counter()
    for i, j in crossing_cells:
        keys = [(i + u, j + v) for u, v in corners]
        crossings = []
        for a, b in zip(keys, keys[1:] + keys[:1], strict=True):
            va, vb = phase[a], phase[b]
            if va == 0:
                key, pos = (a, a), points[a]
            elif (va < 0 and vb > 0) or (vb < 0 and va > 0):
                key = tuple(sorted((a, b)))
                pos = points[a] + (points[b] - points[a]) * (va / (va - vb))
            else:
                continue
            if key not in indices:
                indices[key] = len(xy)
                xy.append(pos)
            crossings.append(indices[key])
        if len(crossings) == 2:
            segments[tuple(sorted(crossings))] += 1
        elif len(crossings) > 2:
            # Resolve saddle cells with the contour backend's quad convention.
            # All other segments above are constructed directly from physical edges.
            from contourpy import contour_generator

            cell = points[i:i + 2, j:j + 2]
            lines = contour_generator(x=cell[..., 0], y=cell[..., 1],
                                      z=phase[i:i + 2, j:j + 2]).lines(0)
            tree = cKDTree(np.asarray(xy)[crossings])
            for line in lines:
                distance, edge = tree.query(line[[0, -1]])
                np.testing.assert_allclose(distance, 0, atol=1e-12)
                segments[tuple(sorted(crossings[k] for k in edge))] += 1
    if not segments:
        raise ValueError("The source field has no two-sided zero front")
    return np.asarray(xy), segments


def pdf_frames(page, panel_labels, *, centered=False):
    """Locate the physical frame immediately below each expected printed label."""
    drawings = page.get_cdrawings()
    images = [im for im in page.get_image_info(xrefs=True) if 3.9 < im["width"] / im["height"] < 4.1]
    if len(images) != len(panel_labels):
        raise ValueError(f"Expected {len(panel_labels)} channel color layers, found {len(images)}")
    panels = []
    # Match whole spans so Sample 1 is distinct from Sample 10 through Sample 19.
    text = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
    spans = [s for block in text["blocks"] for line in block["lines"] for s in line["spans"]]
    for panel_label in panel_labels:
        label, = [fitz.Rect(s["bbox"]) for s in spans if s["text"] == panel_label]
        pos = (label.x0 + label.x1) / 2 if centered else label.x0
        im, = [im for im in images
               if abs((np.mean(im["bbox"][::2]) if centered else im["bbox"][0]) - pos) < 1
               and label.y1 - 1 < im["bbox"][1] < label.y1 + 8]
        img_box = fitz.Rect(im["bbox"])
        horizontals = []
        for path in drawings:
            rect = fitz.Rect(path["rect"])
            if (path["type"] == "s" and len(path["items"]) == 1
                    and rect.height < 1e-5 and abs(rect.x0 - img_box.x0) < 1
                    and abs(rect.x1 - img_box.x1) < 1
                    and min(abs(rect.y0 - edge) for edge in (img_box.y0, img_box.y1)) < 1):
                horizontals.append(rect)
        top, bottom = sorted(horizontals, key=lambda r: r.y0)
        frame = fitz.Rect(top.x0, top.y0, bottom.x1, bottom.y1)
        np.testing.assert_allclose(frame.width / frame.height, 4, atol=1e-5, rtol=0)
        white = [path for path in drawings if path["type"] == "s" and len(path["items"]) >= 3
                 and min(path["color"]) > 0.99 and frame.contains(fitz.Rect(path["rect"]))]
        if not white:
            raise ValueError(f"{panel_label} has no visible vector front")
        panels.append((frame, im, white))
    return panels


def check_strokes(frame, strokes, grid, phase):
    vertices, expected = physical_segments(grid, phase)
    search = cKDTree(vertices)
    edges = Counter()
    worst = 0.0
    physical_vertices = []
    for path in strokes:
        if any(item[0] != "l" for item in path["items"]):
            raise ValueError("Expected the original linear segments of the mapped-grid contour")
        seg = np.array([item[1:3] for item in path["items"]], dtype=np.float64)
        if path["closePath"] and not np.array_equal(seg[-1, 1], seg[0, 0]):
            seg = np.concatenate([seg, [[seg[-1, 1], seg[0, 0]]]])
        seg[..., 0] = 4 * (seg[..., 0] - frame.x0) / frame.width
        seg[..., 1] = (frame.y1 - seg[..., 1]) / frame.height
        distance, nearest = search.query(seg)
        worst = max(worst, float(distance.max()))
        edges.update(tuple(sorted((u, v))) for u, v in nearest if u != v)
        physical_vertices.extend(seg[:, 0])
    if worst > PHYSICAL_LINE_TOLERANCE or edges != expected:
        raise ValueError(f"Drawn zero contour differs from source, max vertex distance {worst:g}, "
                         f"{sum((edges - expected).values())} extra and "
                         f"{sum((expected - edges).values())} missing edges")
    return np.array(physical_vertices), worst


def image_samples(doc, image, mask_xrefs):
    pix = fitz.Pixmap(doc, image["xref"])
    if pix.n != 3:
        raise ValueError(f"Expected an embedded RGB phase layer, found {pix.n} color components")
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    mask = mask_xrefs[image["xref"]]
    alpha = fitz.Pixmap(doc, mask).samples if mask else None
    return rgb, alpha


def check_color(frame, image, rgb, points, phase, lut):
    """Probe the original physical sites in the Gouraud-shaded 450-dpi PDF bitmap."""
    x0, y0, x1, y1 = image["bbox"]
    height, width, _ = rgb.shape
    u = frame.x0 + points[:, 0] * frame.width / 4
    v = frame.y1 - points[:, 1] * frame.height
    x = (u - x0) * width / (x1 - x0) - 0.5
    y = (v - y0) * height / (y1 - y0) - 0.5
    observed = np.column_stack([map_coordinates(rgb[..., k].astype(float), [y, x], order=1)
                                for k in range(3)])
    color_indices = np.floor(len(lut) * (phase + 1.2) / 2.4).astype(int)
    target = 255 * lut[np.clip(color_indices, 0, len(lut) - 1)]
    err = np.max(np.abs(observed - target), axis=1)
    near = np.abs(phase) < 0.85
    if not (np.any(phase < 0) and np.any(near) and np.any(phase > 0.9)):
        raise ValueError("The plotted prediction does not resolve both phases and the interface")
    # Nearby pixel centres average rapidly changing colors inside the interface.
    # Compare all pixels byte-for-byte to the frozen pre-FEM PDF separately.
    if err.max() > 32 or np.median(err[near]) > 10 or np.median(err[phase > 0.9]) > 2:
        raise ValueError(f"Phase palette or raster registration mismatch (maximum RGB error {err.max():g})")
    return float(err.max())


def check_png_front(png, page_size, lines, *, dashed=False):
    """Check the location of the white FEM stroke in the 300-dpi website preview."""
    height, width = png.shape[:2]
    scale = np.array([width, height]) / page_size
    segments = np.array([item[1:3] for path in lines for item in path["items"]]) * scale
    left, top = np.floor(segments.min(axis=(0, 1)) - 3).astype(int)
    right, bottom = np.ceil(segments.max(axis=(0, 1)) + 3).astype(int)
    white = png[top:bottom, left:right].min(axis=2) > 225
    yy, xx = np.nonzero(white)
    if not len(xx):
        raise ValueError("The PNG panel has no light interface stroke")
    pixel_centres = np.column_stack((xx + left + 0.5, yy + top + 0.5))
    if dashed:
        # Test the centres of the drawn dashes. The intervening gaps expose the PINO field.
        probes = []
        for path in lines:
            pattern, offset = path["dashes"].split("]")
            on, off = map(float, pattern.strip("[ ").split())
            if float(offset) != 0 or min(on, off) <= 0:
                raise ValueError("Expected a repeating FEM dash pattern starting at zero")
            vertices = np.array([path["items"][0][1], *(item[2] for item in path["items"])])
            arc = np.r_[0, np.linalg.norm(np.diff(vertices, axis=0), axis=1).cumsum()]
            positions = np.arange(on / 2, arc[-1], on + off)
            if not len(positions):
                raise ValueError("No visible FEM dash on this contour")
            probes.append(np.column_stack([np.interp(positions, arc, v) for v in vertices.T]) * scale)
        probes = np.concatenate(probes)
    else:
        fractions = np.linspace(0, 1, 5)[None, :, None]
        probes = segments[:, :1] * (1 - fractions) + segments[:, 1:] * fractions
    maximum = cKDTree(pixel_centres).query(probes.reshape(-1, 2))[0].max()
    if maximum > 1.75:
        raise ValueError(f"PNG front and independently verified PDF contour differ by {maximum:.2f} pixels")
    return float(maximum)


def check_sample_row(row, fine, grid, prediction, fem):
    if Path(row["reference"]).resolve() != fine.resolve() or row["refinement_status"] != "passed":
        raise ValueError("Published sample row does not identify the accepted FEM reference")
    delta_norm = np.linalg.norm(prediction - fem)
    fem_norm = np.linalg.norm(fem)
    percent = 100 * delta_norm / fem_norm
    np.testing.assert_allclose([float(row[k]) for k in ("error_norm", "reference_norm", "phase_error_pct")],
                               [delta_norm, fem_norm, percent], rtol=1e-12, atol=0)
    x, y = grid.transpose(2, 0, 1)
    # Adjacent original query centers directly give the local mapped cell area.
    cell_area = (x[1, 0] - x[0, 0]) * (y[:, 1] - y[:, 0])[:, None]
    centroids = []
    for field, prefix in ((prediction, "predicted"), (fem, "fem")):
        area = cell_area * np.clip((1 - field) / 2, 0, 1)
        centroid = np.array([(area * v).sum() / area.sum() for v in (x, y)])
        np.testing.assert_allclose([float(row[f"{prefix}_centroid_{a}"]) for a in ("x", "y")],
                                   centroid, rtol=1e-7)
        np.testing.assert_allclose(float(row[f"{prefix}_droplet_area"]), area.sum(), rtol=1e-7)
        centroids.append(centroid)
    return float(percent), float(np.linalg.norm(centroids[0] - centroids[1]))


def audit(pdf, fem_root, output):
    published = read(ASSETS / "channel-midpass24-predictions.json")
    plan = read(ASSETS / "channel-test-extension.json")
    archive = Path(published["archive"])
    if digest(archive) != published["archive_sha256"]:
        raise ValueError("Frozen phase archive no longer matches its pre-FEM publication")
    with np.load(archive, allow_pickle=False) as data:
        ids, coeffs, points, phases = (data[k] for k in ("ids", "amplitudes", "points", "phase"))
        time = float(data["model_time"])
    np.testing.assert_array_equal(ids, DRAW_IDS)
    np.testing.assert_array_equal(ids, [r["draw_id"] for r in plan["new_geometries"]])
    np.testing.assert_array_equal(coeffs, [r["coefficients"] for r in plan["new_geometries"]])
    if time != 4 or points.shape != (24, 3840, 2) or phases.shape != (24, 3840):
        raise ValueError("Expected the frozen t=4 prediction evaluated at all 3,840 physical points")
    original = ASSETS / "channel-midpass24-predictions.pdf"
    png_path = pdf.with_suffix(".png")
    csv_path = pdf.with_suffix(".csv")
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    sample_numbers = range(1, len(ids) + 1)
    np.testing.assert_array_equal([int(r["sample_number"]) for r in rows], sample_numbers)
    np.testing.assert_array_equal([int(r["draw_id"]) for r in rows], ids)
    sources = read(pdf.with_suffix(".json"))["sources"]
    np.testing.assert_array_equal([s["sample_number"] for s in sources], sample_numbers)
    np.testing.assert_array_equal([s["draw_id"] for s in sources], ids)
    if any(float(r["model_time"]) != time or int(r["spatial_points"]) != 3840 for r in rows):
        raise ValueError("Incorrect time or physical query count in published sample table")
    with Image.open(png_path) as preview:
        png = np.asarray(preview.convert("RGB"))
    lut = np.array(read(ROOT / "scripts/colormaps/icefire.json")["colors"][::-1])
    reports = []
    with fitz.open(pdf) as overlay, fitz.open(original) as baseline:
        if (len(overlay) != 1 or not overlay[0].search_for("t = 4")
                or not overlay[0].search_for("FEM interface")
                or not overlay[0].search_for("Predicted phase")):
            raise ValueError("Expected one t=4 predicted-phase figure labeled with the FEM interface")
        frames = pdf_frames(overlay[0], [f"Sample {n:02d}" for n in sample_numbers])
        originals = pdf_frames(baseline[0], [f"ID {i:02d}" for i in ids])
        masks = [{image[0]: image[1] for image in doc[0].get_images()} for doc in (overlay, baseline)]
        for k, (draw_id, panel, old) in enumerate(zip(ids, frames, originals, strict=True)):
            case = fem_root / f"case_{draw_id:03d}"
            fine = case / "bdf-fine.npz"
            validation = read(case / "reference-validation.json")
            if validation["status"] != "passed" or Path(validation["reference"]).resolve() != fine.resolve():
                raise ValueError(f"Draw {draw_id} has no passing refinement record for this FEM reference")
            with np.load(fine, allow_pickle=False) as ref:
                np.testing.assert_array_equal(ref["points"], points[k])
                np.testing.assert_array_equal(ref["amplitudes"], coeffs[k])
                idx, = np.flatnonzero(ref["time"] == time)
                fem = ref["fields"][idx, :, 0].reshape(96, 40)
            frame, image, lines = panel
            old_frame, old_image, _ = old
            np.testing.assert_allclose(tuple(frame), tuple(old_frame), atol=1e-4, rtol=0)
            np.testing.assert_allclose(image["bbox"], old_image["bbox"], atol=1e-4, rtol=0)
            rgb, alpha = image_samples(overlay, image, masks[0])
            old_rgb, old_alpha = image_samples(baseline, old_image, masks[1])
            if not np.array_equal(rgb, old_rgb) or alpha != old_alpha:
                raise ValueError(f"Draw {draw_id} changed the frozen prediction's RGB or transparency")
            color_error = check_color(frame, image, rgb, points[k], phases[k], lut)
            grid = points[k].reshape(96, 40, 2)
            prediction = phases[k].astype(np.float64).reshape(96, 40)
            percent, displacement = check_sample_row(rows[k], fine, grid, prediction, fem)
            vertices, dist = check_strokes(frame, lines, grid, fem)
            page_size = np.array([overlay[0].rect.width, overlay[0].rect.height])
            png_distance = check_png_front(png, page_size, lines)
            pred_vertices, _ = physical_segments(grid, prediction)
            reports.append(dict(sample_number=sample_numbers[k], draw_id=int(draw_id),
                                reference=str(fine), reference_sha256=digest(fine),
                                fem_front_segments=len(vertices), maximum_vertex_distance=dist,
                                maximum_front_distance_to_png_white_pixel=png_distance,
                                phase_relative_l2_pct=percent, centroid_displacement=displacement,
                                maximum_drawn_vertex_distance_to_pino=float(cKDTree(pred_vertices).query(vertices)[0].max()),
                                maximum_node_rgb_error_levels=color_error))
    result = dict(status="passed", model_time=time, pdf=str(pdf), pdf_sha256=digest(pdf),
                  png=str(png_path), png_sha256=digest(png_path),
                  sample_table=str(csv_path), sample_table_sha256=digest(csv_path),
                  native_reference="bdf-fine.npz fields at original mapped points; phase component zero",
                  frozen_prediction_archive=str(archive), frozen_prediction_sha256=published["archive_sha256"],
                  frozen_pdf=str(original), matched_source_nodes=len(ids)*3840,
                  contour_tolerance_physical=PHYSICAL_LINE_TOLERANCE,
                  exact_frozen_rgb_and_mask_by_draw=True, cases=reports)
    if output is not None:
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Verified independent FEM zero fronts and frozen PINO color layers on {len(reports)} draws "
          f"at t={time:g}. Worst vertex distance {max(r['maximum_vertex_distance'] for r in reports):.3g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--fem-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional audit receipt as JSON")
    audit(**vars(parser.parse_args()))
