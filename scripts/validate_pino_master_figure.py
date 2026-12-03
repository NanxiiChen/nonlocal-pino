"""Check the editable architecture diagram and its web preview at print size."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import fitz
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SVG = "{http://www.w3.org/2000/svg}"


def svg_points(group):
    path = group.find(SVG + "path").attrib["d"]
    values = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", path)
    return np.asarray(values, dtype=float).reshape(-1, 2)


def read_straight_routes(groups):
    """Read actual shaft starts and arrow tips, independently of SVG group order."""
    ids = {name[:-6] for name in groups if name.startswith("route-") and name.endswith("-shaft")}
    heads = {name[:-5] for name in groups if name.startswith("route-") and name.endswith("-head")}
    if not ids or ids != heads:
        raise ValueError("Each SVG route must have one shaft and one head")
    routes = {}
    for route in ids:
        shaft = groups[route + "-shaft"]
        head = groups[route + "-head"]
        points, triangle = svg_points(shaft), svg_points(head)
        if points.shape != (2, 2) or triangle.shape != (3, 2):
            raise ValueError(f"{route} must have one straight shaft and a triangular head")
        side_lengths = np.linalg.norm(np.roll(triangle, -1, axis=0) - triangle, axis=1)
        tip_index = (int(np.argmin(side_lengths)) + 2) % 3
        tip = triangle[tip_index]
        base = np.delete(triangle, tip_index, axis=0).mean(axis=0)
        shaft_vector = points[1] - points[0]
        direction = tip - base
        if (np.linalg.norm(direction) == 0 or np.dot(shaft_vector, direction) <= 0
                or not np.allclose(points[1], base, atol=.015, rtol=0)
                or abs(shaft_vector[0] * direction[1] - shaft_vector[1] * direction[0]) > .015):
            raise ValueError(f"{route} has a misaligned or disconnected arrowhead")
        routes[route.removeprefix("route-")] = (points[0], tip)
    return routes


def measure_state_flow(routes, boxes, states):
    """Measure each directed edge against operation faces and printed state labels."""
    links = {
        "lift-h0": ("spatial-lift-box", "h0"),
        "layer-query": ("h0", "spatial_layer"),
        "boundary-mean": ("point-read-box", "point-mean-box"),
        "bulk-mean": ("point-read-box", "point-mean-box"),
        "patch-update": ("patch-read-box", "spatial-update-box"),
        "mean-update": ("point-mean-box", "spatial-update-box"),
        "layer-output": ("spatial-update-box", "h1"),
        "state-continuation": ("h1", "ellipsis"),
        "state-final": ("ellipsis", "hNc"),
        "spatial-output": ("hNc", "time-input-linear"),
    }
    measured = {}
    for name, (source, target) in links.items():
        if name not in routes:
            raise ValueError(f"Missing directed spatial route {name}")
        distances = []
        for node, endpoint in zip((source, target), routes[name], strict=True):
            face = states[node] if node in states else boxes[node]
            low, high = np.asarray(tuple(face)).reshape(2, 2)
            outside = np.maximum(np.maximum(low - endpoint, endpoint - high), 0)
            distance = np.linalg.norm(outside)
            if not outside.any():
                distance = min(np.min(endpoint - low), np.min(high - endpoint))
            gap_mm = distance * 25.4 / 72
            limit_mm = 1.5 if node in states else .6
            if gap_mm > limit_mm:
                raise ValueError(f"{name} misses {node} by {gap_mm:.2f} mm")
            distances.append(round(gap_mm, 3))
        measured[name] = dict(source=source, target=target, endpoint_gaps_mm=distances)
    for boundary_port, bulk_port in zip(routes["boundary-mean"], routes["bulk-mean"], strict=True):
        if boundary_port[1] >= bulk_port[1]:
            raise ValueError("The two point messages must keep their order from Cross-attn to Mean")
    for name in ("layer-output", "spatial-output"):
        start, tip = routes[name]
        if tip[0] <= start[0]:
            raise ValueError(f"{name} must move right between the state column and its neighboring operation")
    for name in ("state-continuation", "state-final"):
        start, tip = routes[name]
        if tip[1] <= start[1] or abs(tip[0] - start[0]) > .25 * 72 / 25.4:
            raise ValueError(f"{name} must descend the vertical column of spatial states")
    # The other directed spatial edges may angle up or down between operations.
    layer = boxes["spatial_layer"]
    for start, tip in routes.values():
        if layer.contains(fitz.Point(*start)) and tip[0] < start[0] - .25 * 72 / 25.4:
            raise ValueError("Backward connector in the spatial layer")
    return measured


def check_svg(svg_file, page_size, notation):
    svg = ET.parse(svg_file).getroot()
    view_box = [float(n) for n in svg.attrib["viewBox"].split()]
    np.testing.assert_allclose(view_box, [0, 0, *page_size], rtol=0, atol=0.01)
    for tag in ("title", "desc"):
        if not svg.findtext(SVG + tag, "").strip():
            raise ValueError(f"SVG is missing its accessible {tag}")
    groups = {node.get("id"): node for node in svg.iter(SVG + "g") if node.get("id")}
    faces = {}
    for block, subscript in notation["subscripts"].items():
        prefix = f"{block}-sheet-"
        sheets = {name for name in groups if name.startswith(prefix)}
        expected = {f"{prefix}{i+1}" for i in range(notation["sheets"])}
        if sheets != expected or any(groups[name].find(SVG + "path") is None for name in sheets):
            raise ValueError(f"Incorrect vector stack for {block}")
        # SVG shares PDF point coordinates. The named front face disambiguates
        # its extent from the two overlapping sheets behind it.
        points = svg_points(groups[f"{block}-sheet-1"])
        face = fitz.Rect(*points.min(axis=0), *points.max(axis=0))
        faces[block] = face
        for suffix, expected_text in (("depth-prefix", "× N"), ("depth", subscript)):
            marker = groups[f"{block}-{suffix}"].find(SVG + "text")
            if marker is None or "".join(marker.itertext()).strip() != expected_text:
                raise ValueError(f"Incorrect {suffix} for {block}")
            size = re.search(r"font-size:\s*([\d.]+)px", marker.attrib["style"])
            if size is None or not 5.39 <= float(size.group(1)) <= 6.11:
                raise ValueError(f"The {suffix} of {block} must fit the 5.4–6.1 pt depth type scale")
            anchor = fitz.Point(float(marker.attrib["x"]), float(marker.attrib["y"]))
            if not face.contains(anchor):
                raise ValueError(f"The {suffix} anchor is outside the {block} front face")
    labels = ["".join(node.itertext()).strip() for node in svg.iter(SVG + "text")]
    routes = read_straight_routes(groups)
    operations = {}
    for name in ("spatial-lift-box", "patch-read-box", "point-read-box", "point-mean-box",
                 "spatial-update-box", "time-input-linear"):
        points = svg_points(groups[name])
        operations[name] = fitz.Rect(*points.min(axis=0), *points.max(axis=0))
    return labels, routes, faces, operations


def measure_depth_insets(page, drawings, faces, subscripts):
    """Measure the entire printed prefix and subscript against each PDF front face."""
    result = {}
    for block, face in faces.items():
        if not any(d["fill"] and np.allclose(tuple(d["rect"]), tuple(face), atol=.02, rtol=0)
                   for d in drawings):
            raise ValueError(f"Missing the {block} front face in the PDF")
        parts = page.search_for("× N" + subscripts[block], clip=face)
        if not parts:
            raise ValueError(f"Missing the full editable depth inside {block}")
        bounds = fitz.Rect(parts[0])
        for rect in parts[1:]:
            bounds |= rect
        right = (face.x1 - bounds.x1) * 25.4 / 72
        bottom = (face.y1 - bounds.y1) * 25.4 / 72
        if not face.contains(bounds) or not (.45 <= right <= 1.05 and .45 <= bottom <= 1.05):
            raise ValueError(f"{block} depth is outside the lower-right corner: "
                             f"right inset {right:.3f} mm, bottom inset {bottom:.3f} mm")
        result[block] = dict(right=round(right, 3), bottom=round(bottom, 3))
    return result


def check_first_row(page, drawings, palette):
    """Measure the five panel outlines and their four-column arrangement in the PDF."""
    roles = {"blue": ("regular_encoder", "parametric_encoder"), "amber": ("spatial_attention",),
             "green": ("time_decoder",), "purple": ("physics_training",)}
    frames = {}
    for hue, names in roles.items():
        rgb = tuple(bytes.fromhex(palette[hue + "_line"].lstrip("#")))
        matches = []
        for drawing in drawings:
            bounds = drawing["rect"]
            if (bounds.width < .1 * page.rect.width or bounds.height < .3 * page.rect.height
                    or not re.search(r"\[\s*\d", drawing["dashes"] or "")):
                continue
            if tuple(round(channel * 255) for channel in drawing["color"]) == rgb:
                matches.append(drawing)
        if len(matches) != len(names):
            raise ValueError(f"Expected {len(names)} large dashed {hue} PDF frames; found {len(matches)}")
        for name, drawing in zip(names, sorted(matches, key=lambda d: d["rect"].y0), strict=True):
            frames[name] = drawing

    points_to_mm = 25.4 / 72
    upper, lower = frames["regular_encoder"], frames["parametric_encoder"]
    top, bottom = upper["rect"], lower["rect"]
    np.testing.assert_allclose([top.x0, top.x1], [bottom.x0, bottom.x1], rtol=0,
                               atol=.01 / points_to_mm, err_msg="The encoders must align horizontally")
    gap_mm = (bottom.y0 - top.y1 - (upper["width"] + lower["width"]) / 2) * points_to_mm
    if gap_mm <= .01:
        raise ValueError("The encoder panel strokes must have a visible gap between them")
    for title, box in (("Regular geometry", top), ("Parametric geometry", bottom),
                       ("Spatial decoder", frames["spatial_attention"]["rect"]),
                       ("Physics training", frames["physics_training"]["rect"])):
        if len(page.search_for(title, clip=box)) != 1:
            raise ValueError(f"Missing or duplicated {title!r} heading inside its PDF frame")

    spatial = frames["spatial_attention"]["rect"]
    if "".join(page.get_textbox(spatial).split()).count("×Nc") != 1:
        raise ValueError("Expected one depth mark on the complete spatial layer")
    columns = [top | bottom, spatial, frames["time_decoder"]["rect"], frames["physics_training"]["rect"]]
    outline = np.array([(rect.y0, rect.y1) for rect in columns]) * points_to_mm
    if np.any(np.ptp(outline, axis=0) > .01):
        raise ValueError(f"Column envelopes disagree in top or bottom (mm): {outline.tolist()}")
    gaps_mm = np.array([right.x0-left.x1 for left, right in zip(columns, columns[1:])]) * points_to_mm
    if np.any(gaps_mm <= 0) or np.ptp(gaps_mm) > .01:
        raise ValueError(f"Expected four equally spaced columns from encoder to training; gaps (mm): {gaps_mm}")
    if any(other.width >= spatial.width for other in (columns[0], columns[2], columns[3])):
        raise ValueError("Spatial decoder must be the widest measured PDF column")
    bounds_mm = {name: [round(value * points_to_mm, 3) for value in drawing["rect"]]
                 for name, drawing in frames.items()}
    return bounds_mm, round(gap_mm, 3)


def check_spatial_features(page, bounds_mm, layer):
    """Read the coordinate lift and the sequence of states from editable PDF text."""
    pt_to_mm = 25.4 / 72
    clip = fitz.Rect([v / pt_to_mm for v in bounds_mm])
    words = page.get_text("words", clip=clip)
    labels = {}
    for name in ("h0", "h1", "hNc"):
        matches = [fitz.Rect(word[:4]) for word in words if word[4] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one editable {name} state symbol in the spatial decoder")
        labels[name] = matches[0]
    dots = [fitz.Rect(char["bbox"]) for block in page.get_text("rawdict", clip=clip)["blocks"]
            if block["type"] == 0 for line in block["lines"] for span in line["spans"]
            for char in span["chars"] if char["c"] == "·"]
    if len(dots) != 3:
        raise ValueError("Expected three editable dots in the vertical state ellipsis")
    centers = np.array([((r.x0+r.x1)/2, (r.y0+r.y1)/2) for r in dots])
    if np.ptp(centers[:, 0]) * pt_to_mm > .25 or np.min(np.diff(np.sort(centers[:, 1]))) <= 0:
        raise ValueError("The ellipsis dots must occupy three separate rows on one vertical axis")
    labels["ellipsis"] = dots[0] | dots[1] | dots[2]
    first, middle, last = labels["h1"], labels["ellipsis"], labels["hNc"]
    axis = centers[:, 0].mean()
    if not (layer.x1 < min(first.x0, middle.x0, last.x0)
            and first.y1 < middle.y0 and middle.y1 < last.y0
            and first.x0 <= axis <= first.x1 and last.x0 <= axis <= last.x1):
        raise ValueError("The states must descend one column to the right of the complete spatial layer")
    for phrase in ("Fourier + Linear", "or", "Update", "Q"):
        matches = [fitz.Rect(word[:4]) for word in words if word[4] == phrase]
        if phrase == "Fourier + Linear":
            matches = page.search_for(phrase, clip=clip)
        if len(matches) != 1:
            raise ValueError(f"Expected one {phrase!r} label in the spatial panel")
        labels[phrase] = matches[0]
    if not layer.contains(labels["or"]):
        raise ValueError("The alternative geometry reads must be marked inside their shared layer")
    return labels


def check_temporal_features(page, bounds_mm):
    """Locate a standalone input time and its explicit Fourier features in the time decoder."""
    pt_to_mm = 25.4 / 72
    clip = fitz.Rect([v / pt_to_mm for v in bounds_mm])
    times = [fitz.Rect(word[:4]) for word in page.get_text("words", clip=clip) if word[4] == "t"]
    features = page.search_for("Fourier features", clip=clip)
    if len(times) != 1 or len(features) != 1:
        raise ValueError("The time decoder must contain one editable t input and one Fourier features label")
    return {name: [round(v * pt_to_mm, 3) for v in rect]
            for name, rect in (("t", times[0]), ("Fourier features", features[0]))}


def check_attention_ports(page, drawings, palette, faces):
    """Verify independent PDF labels, front faces, incoming ports and their ordering."""
    def fill_hex(drawing):
        return bytes(round(c * 255) for c in drawing["fill"]).hex() if drawing["fill"] else ""

    arrows = []
    for drawing in drawings:
        items = drawing["items"]
        if drawing["type"] != "f" or len(items) != 3 or not all(item[0] == "l" for item in items):
            continue
        vertices = np.array([tuple(item[1]) for item in items])
        # The arrow tip lies opposite the short base, regardless of shaft orientation.
        side_lengths = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
        i = (int(np.argmin(side_lengths)) + 2) % 3
        tip = vertices[i]
        direction = tip - np.delete(vertices, i, axis=0).mean(axis=0)
        arrows.append((fill_hex(drawing), tip, direction))

    nodes = [
        ("spatial_layer", (("top", "amber"),)),
        ("patch-read-box", (("left", "wire"),)),
        ("point-read-box", (("left", "green"), ("left", "blue"))),
        ("point-mean-box", (("left", "green"), ("left", "blue"))),
    ]
    receipt = {}
    for name, ports in nodes:
        box = faces[name]
        if not any(d["fill"] and np.allclose(tuple(d["rect"]), tuple(box), atol=.02, rtol=0)
                   for d in drawings):
            raise ValueError(f"Missing PDF operation face for {name}")
        tips = {}
        tips = {}
        for side, wire in ports:
            axis, sign, edge, low, high = {
                "left": (0, 1, box.x0, box.y0, box.y1),
                "top": (1, 1, box.y0, box.x0, box.x1),
                "bottom": (1, -1, box.y1, box.x0, box.x1),
            }[side]
            candidates = []
            for color, tip, direction in arrows:
                if color != palette[wire][1:].lower() or sign * direction[axis] <= 0:
                    continue
                gap_mm = sign * (edge - tip[axis]) * 25.4 / 72
                if -.15 <= gap_mm <= .45 and low < tip[1-axis] < high:
                    candidates.append(tip)
            if len(candidates) != 1:
                raise ValueError(f"Expected one {wire} arrow entering {name} from {side}, found {len(candidates)}")
            tips[f"{side}_{wire}"] = np.round(candidates[0] * 25.4 / 72, 3).tolist()
        receipt[name] = tips
    if receipt["point-read-box"]["left_green"][1] >= receipt["point-read-box"]["left_blue"][1]:
        raise ValueError("The shared Cross-attn face must receive boundary above bulk")
    if receipt["point-mean-box"]["left_green"][1] >= receipt["point-mean-box"]["left_blue"][1]:
        raise ValueError("The two message arrows must enter Mean through distinct, ordered ports")
    return receipt, len(arrows)


def editable_probe(content, span, font_file):
    """Replace a label on a disposable PDF copy and read the replacement back."""
    with fitz.open(stream=content, filetype="pdf") as doc:
        page = doc[0]
        page.add_redact_annot(span["bbox"], fill=False)
        page.apply_redactions(images=0, graphics=0)
        replacement = "Test"
        page.insert_text(span["origin"], replacement, fontname="probe_font",
                         fontfile=str(font_file), fontsize=span["size"])
        with fitz.open(stream=doc.tobytes(), filetype="pdf") as edited:
            if not edited[0].search_for(replacement):
                raise ValueError(f"Could not edit PDF label {span['text']!r}")
    return span["text"]


def compare_preview(page, png_file, dpi):
    with Image.open(png_file) as image:
        expected_size = np.array([page.rect.width, page.rect.height]) * dpi / 72
        np.testing.assert_allclose(image.size, expected_size, rtol=0, atol=1.01)
        png_size = list(image.size)
        # Composite an alpha preview on paper just like the PDF rasterizer.
        rgba = image.convert("RGBA")
        preview = Image.new("RGB", image.size, "white")
        preview.paste(rgba, mask=rgba.getchannel("A"))
    ink = preview.convert("L").point(lambda value: 255 if value < 242 else 0).getbbox()
    if ink is None:
        raise ValueError("The PNG preview is blank")
    margins_px = (ink[0], ink[1], png_size[0] - ink[2], png_size[1] - ink[3])
    margins_mm = [round(px * 25.4 / dpi, 3) for px in margins_px]
    raster = page.get_pixmap(dpi=dpi, alpha=False)
    pdf_image = Image.frombytes("RGB", (raster.width, raster.height), raster.samples)
    # Average over about 1 mm per cell so glyph/edge antialiasing differences
    # between vector and PNG renderers do not dominate the comparison.
    cells = tuple(round(side * 25.4 / 72) for side in (page.rect.width, page.rect.height))
    pixels = [np.asarray(im.resize(cells, Image.Resampling.BOX), dtype=float)
              for im in (pdf_image, preview)]
    error = np.abs(pixels[0] - pixels[1])
    if error.mean() > 4 or np.quantile(error, .99) > 22:
        raise ValueError(f"PDF and PNG differ in the page layout or colors (mean {error.mean():.2f})")
    return dict(pixels=png_size, ink_margins_mm_left_top_right_bottom=margins_mm,
                ink_width_fraction=(ink[2] - ink[0]) / png_size[0],
                mean_rgb_difference=float(error.mean()),
                p99_rgb_difference=float(np.quantile(error, .99)))


def audit(spec_path):
    spec = json.loads(spec_path.read_text())
    files = {name: ROOT / path for name, path in spec["repository_outputs"].items()}
    font_file = Path(spec["typography"]["font_file"])
    content = files["pdf"].read_bytes()
    with fitz.open(stream=content, filetype="pdf") as doc:
        if len(doc) != 1:
            raise ValueError("The architecture diagram should occupy one landscape page")
        page = doc[0]
        pt = [page.rect.width, page.rect.height]
        mm = np.array(pt) * 25.4 / 72
        np.testing.assert_allclose(mm, spec["figure_mm"], atol=0.01, rtol=0)
        if mm[0] <= mm[1]:
            raise ValueError(f"Expected a landscape diagram, got {mm}")
        labels, routes, faces, operations = check_svg(files["svg"], pt, spec["stack_notation"])
        fitz.TOOLS.set_small_glyph_heights(True)
        lines = [line for block in page.get_text("dict")["blocks"] if block["type"] == 0
                 for line in block["lines"] if any(span["text"].strip() for span in line["spans"])]
        spans = [span for line in lines for span in line["spans"] if span["text"].strip()]
        if not spans or not labels:
            raise ValueError("Diagram labels must remain editable in both SVG and PDF")
        # Captions and math may use multiple spans or differ in whitespace.
        characters = lambda texts: Counter(c for text in texts for c in text if not c.isspace())
        if characters(labels) != characters(s["text"] for s in spans):
            raise ValueError("SVG and PDF contain different editable labels")
        for span in spans:
            if not 4.99 <= span["size"] <= 7.01 or not page.rect.contains(fitz.Rect(span["bbox"])):
                raise ValueError(f"Text size or bounds at print scale: {span['text']!r}")
        max_overlap = 0.
        for first, second in combinations(lines, 2):
            a, b = fitz.Rect(first["bbox"]), fitz.Rect(second["bbox"])
            overlap = (a & b).get_area() / min(a.get_area(), b.get_area())
            max_overlap = max(max_overlap, overlap)
            if overlap > .12:
                raise ValueError(f"Overlapping label lines: {first['spans'][0]['text']!r}, "
                                 f"{second['spans'][0]['text']!r}")
        fonts = []
        for xref, _, kind, name, *_ in page.get_fonts(full=True):
            if kind not in ("TrueType", "Type0") or not doc.extract_font(xref)[3]:
                raise ValueError(f"Expected embedded TrueType label font, got {name}, {kind}")
            fonts.append(dict(name=name, type=kind))
        if not any("Helvetica" in f["name"] for f in fonts):
            raise ValueError("The page does not use embedded Helvetica")
        drawings = page.get_drawings()
        if not drawings:
            raise ValueError("Expected editable schematic geometry")
        for drawing in drawings:
            if not page.rect.contains(drawing["rect"]):
                raise ValueError(f"Vector artwork crosses page boundary at {drawing['rect']}")
        fills = Counter("#" + "".join(f"{round(v * 255):02X}" for v in d["fill"])
                        for d in drawings if d["fill"] is not None and len(d["fill"]) == 3)
        fill_roles = {role: fills[value.upper()] for role, value in spec["palette"].items()
                      if role.endswith("_fill")}
        for role in ("blue_fill", "green_fill"):
            if not fill_roles[role]:
                raise ValueError(f"The PDF is missing its declared {role} color")
        ordinary = next(s for s in spans if len(s["text"]) >= 4 and s["text"].isascii())
        symbolic = next((s for s in spans if any(ord(c) > 127 for c in s["text"])), None)
        probes = [editable_probe(content, s, font_file) for s in (ordinary, symbolic) if s is not None]
        preview = compare_preview(page, files["png"], spec["dpi"])
        insets = measure_depth_insets(page, drawings, faces, spec["stack_notation"]["subscripts"])
        frames_mm, encoder_gap_mm = check_first_row(page, drawings, spec["palette"])
        layer = faces["spatial_layer"]
        state_labels = check_spatial_features(page, frames_mm["spatial_attention"], layer)
        boxes = {**operations, "spatial_layer": layer}
        for name, expected in (("patch-read-box", "Patch cross-attn"), ("point-read-box", "Point cross-attn"),
                               ("point-mean-box", "Mean"), ("spatial-update-box", "Update")):
            if not layer.contains(boxes[name]) or not page.search_for(expected, clip=boxes[name]):
                raise ValueError(f"Expected a labelled {expected} operation within the common layer")
        if not boxes["patch-read-box"].y1 < state_labels["or"].y0 < boxes["point-read-box"].y0:
            raise ValueError("The 'or' label must separate the patch and point reads")
        state_flow = measure_state_flow(routes, boxes, state_labels)
        ports, pdf_arrowheads = check_attention_ports(page, drawings, spec["palette"], boxes)
        straight_routes = len(routes)
        if pdf_arrowheads != straight_routes:
            raise ValueError(f"{pdf_arrowheads} PDF arrowheads but {straight_routes} straight SVG routes")
        geometry = dict(page_mm=[round(v, 2) for v in mm], vector_paths=len(drawings),
                        raster_layers=len(page.get_image_info()), vector_fill_colors=dict(fills),
                        palette_fill_paths=fill_roles,
                        first_row_pdf_bounds_mm=frames_mm, encoder_clear_gap_mm=encoder_gap_mm,
                        spatial_feature_labels_mm={name: np.round(np.asarray(tuple(rect))*25.4/72, 3).tolist()
                                                   for name, rect in state_labels.items()},
                        temporal_feature_labels_mm=check_temporal_features(page, frames_mm["time_decoder"]),
                        depth_label_insets_mm=insets, attention_port_tips_mm=ports,
                        spatial_state_paths=state_flow,
                        spatial_operation_bounds_mm={k: np.round(np.asarray(tuple(v))*25.4/72, 3).tolist()
                                                     for k, v in boxes.items()},
                        straight_svg_routes=straight_routes,
                        pdf_arrowheads=pdf_arrowheads)
    return dict(status="passed", specification=str(spec_path.relative_to(ROOT)),
                outputs={k: dict(path=str(v.relative_to(ROOT)), bytes=v.stat().st_size,
                                 sha256=hashlib.sha256(v.read_bytes()).hexdigest()) for k, v in files.items()},
                geometry=geometry, verified_stack_notation=spec["stack_notation"], pdf_fonts=fonts,
                font_range_pt=[round(f(s["size"] for s in spans), 3) for f in (min, max)],
                editable_labels=labels, maximum_line_box_overlap_fraction=max_overlap,
                edited_copy_probes=probes, png_preview=preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.spec.resolve())
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
