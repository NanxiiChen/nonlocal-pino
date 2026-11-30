"""Sample the delivered 64-page PDF against independently evaluated source P1 fields."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import fitz
import matplotlib as mpl
import numpy as np
from scipy.spatial import cKDTree


ROWS = ("reference", "nonlocal_replay", "fem_weak", "local_ad")
COLS = ("phase", "concentration", "phase_error", "concentration_error")
PALETTES = ("viridis", "viridis", "RdBu_r", "RdBu_r")
SHARED_LIMITS = np.array([[0,1], [-.05,1], [-.83,.83], [-.91,.91]])
NX, NY = 435, 261
PER_PT = 325/72


def load_case(case):
    with np.load(case["reference"]) as f:
        xy, tri, times = f["points"], f["triangles"], f["times"]
        np.testing.assert_allclose(f["physical_time"], np.arange(11)*35, atol=1e-12, rtol=0)
        reference = f["fields"][-1].astype(float)
    rows = [reference]
    for arm in ROWS[1:]:
        with np.load(case["predictions"][arm]) as f:
            np.testing.assert_array_equal(f["points"], xy)
            np.testing.assert_array_equal(f["times"], times)
            y = f["prediction"][-1].astype(float)
        rows.append(np.column_stack((y, y-reference)))
    return xy*50, tri, rows


def probes(xy, triangles):
    """Locate sample points without Matplotlib's triangle finder or the renderer."""
    ix, iy = np.meshgrid(np.arange(8,NX-8,7), np.arange(8,NY-8,7))
    pixel = np.column_stack((ix.ravel(), iy.ravel()))
    # Neighbourhoods are used only for the finite resolution of PDF composition.
    offsets = np.array([(x,y) for y in (-1,0,1) for x in (-1,0,1)])
    coordinates = (pixel[:,None,:] + offsets + .5) * [50/NX, 30/NY]
    sides = np.sort(np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]]),axis=1)
    unique, count = np.unique(sides, return_counts=True, axis=0)
    boundary = xy[unique[count == 1]]
    max_half = np.linalg.norm(boundary[:,0] - boundary[:,1], axis=1).max()/2
    nearest = cKDTree(boundary.reshape(-1,2)).query(coordinates[:,4])[0]

    nodes = xy[triangles]
    cells = cKDTree(nodes.mean(axis=1)).query(coordinates.reshape(-1,2), k=16)[1]
    inverse = np.linalg.inv(np.stack((nodes[:,1]-nodes[:,0],nodes[:,2]-nodes[:,0]),axis=-1))
    delta = coordinates.reshape(-1,2)[:,None,:]-nodes[cells,0]
    uv = np.einsum("nkij,nkj->nki", inverse[cells], delta)
    weight = np.concatenate((1-uv.sum(axis=-1,keepdims=True),uv),axis=2)
    contains = weight.min(axis=2) >= -1e-11
    which = contains.argmax(axis=1)
    n = np.arange(len(which))
    verts = triangles[cells[n,which]].reshape(-1,9,3)
    wt = weight[n,which].reshape(-1,9,3)
    # Every boundary point lies within max_half of a boundary vertex. The
    # 0.65 µm exclusion leaves room for the 3×3 footprint and the stroke width.
    keep = (nearest > max_half+.65) & contains.any(axis=1).reshape(-1,9).all(axis=1)
    if keep.sum() < 1000:
        raise ValueError(f"Too few material-interior samples: {keep.sum()}")
    return pixel[keep], verts[keep], wt[keep]


def pdf_panels(page):
    images = [im for im in page.get_image_info(xrefs=True) if (im["width"],im["height"]) == (NX,NY)]
    if len(images) != 14:
        raise ValueError("Expected 14 full-size embedded field panels")
    panels = {}
    for r in range(4):
        for c in range(2 if r == 0 else 4):
            # Source y is physical depth from the exposed upper wall (increasing
            # downward). PyMuPDF page coordinates also increase downward.
            x_mm, y_mm = 14+38*c, 136-(96-26*r+20.4)
            rect = np.array([x_mm,y_mm,x_mm+34,y_mm+20.4])*72/25.4
            matches = [im for im in images if np.max(np.abs(rect-im["bbox"])) < .25]
            if len(matches) != 1:
                raise ValueError(f"Missing physical field panel at row {r}, column {c}")
            panels[r,c] = matches[0]
    return panels


def rgb_buffer(pix):
    if pix.n != 3:
        raise ValueError("Opaque RGB pixmap required")
    return np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)


def check(index, source, output):
    case_list = sorted(json.loads(index.read_text())["cases"], key=lambda v:v["test_id"])
    if [v["test_id"] for v in case_list] != list(range(64)):
        raise ValueError("Incomplete source ID set")
    low,high = np.full(4,np.inf), np.full(4,-np.inf)
    result = []
    with fitz.open(source) as document:
        if len(document) != 64:
            raise ValueError("Incomplete PDF")
        for number,case in enumerate(case_list):
            page = document[number]
            if re.findall(r"Test ID\s*(\d{3})",page.get_text()) != [f"{case['test_id']:03d}"]:
                raise ValueError(f"Wrong test ID on PDF page {number+1}")
            xy, tri, rows = load_case(case)
            pixel, verts, wt = probes(xy,tri)
            panels = pdf_panels(page)
            page_rgb = rgb_buffer(page.get_pixmap(matrix=fitz.Matrix(PER_PT,PER_PT),
                                                   colorspace=fitz.csRGB,alpha=False))
            for r,values in enumerate(rows):
                cols = values.shape[1]
                low[:cols] = np.minimum(low[:cols],values.min(axis=0))
                high[:cols] = np.maximum(high[:cols],values.max(axis=0))
                material = np.einsum("nsv,nsvc->nsc", wt, values[verts])
                for c in range(cols):
                    im = panels[r,c]
                    x0,y0,x1,y1 = im["bbox"]
                    # Absolute paper coordinates register each image to its
                    # labelled method row and channel column, including holes.
                    ij = np.floor((np.array([x0,y0])+(pixel+.5)*[(x1-x0)/NX,(y1-y0)/NY])*PER_PT).astype(int)
                    composed = page_rgb[ij[:,1],ij[:,0]].astype(int)
                    raw = rgb_buffer(fitz.Pixmap(document,im["xref"]))[pixel[:,1],pixel[:,0]].astype(int)
                    a,b = SHARED_LIMITS[c]
                    ideal = mpl.colormaps[PALETTES[c]]((material[:,:,c]-a)/(b-a),bytes=True)[:,:,:3].astype(int)
                    centre = ideal[:,4]
                    raw_gap = np.abs(raw-centre).max()
                    composite_gap = np.abs(composed-centre).max()
                    max_rgb, min_rgb = ideal.max(axis=1), ideal.min(axis=1)
                    envelope_gap = int(np.maximum.reduce([composed-max_rgb,min_rgb-composed,
                                                          np.zeros_like(composed)]).max())
                    flat = (max_rgb-min_rgb).max(axis=1) <= 2
                    flat_gap = int(np.abs(composed[flat]-centre[flat]).max()) if flat.any() else None
                    if (raw_gap > 1 or envelope_gap > 2 or flat.sum() < 80 or flat_gap > 3
                            or len(np.unique(centre,axis=0)) < 8):
                        raise ValueError(f"Page {number+1}, {ROWS[r]} {COLS[c]}: native {raw_gap}, "
                                         f"composite envelope {envelope_gap}, locally uniform {flat_gap}, "
                                         f"{flat.sum()} uniform samples")
                    result.append(dict(test_id=case["test_id"],method=ROWS[r],channel=COLS[c],
                                       tested_material_points=len(pixel),near_uniform_points=int(flat.sum()),
                                       distinct_reference_colors=len(np.unique(centre,axis=0)),
                                       embedded_max_rgb_error=int(raw_gap),composited_max_central_error=int(composite_gap),
                                       composited_max_envelope_excess=envelope_gap,near_uniform_max_rgb_error=flat_gap))
            if (number+1)%16 == 0:
                print(f"Verified field colors on {number+1}/64 actual PDF pages",flush=True)
    if np.any(low < SHARED_LIMITS[:,0]-1e-12) or np.any(high > SHARED_LIMITS[:,1]+1e-12):
        raise ValueError("Declared color limits clip the source fields")
    if len(result) != 64*14:
        raise ValueError("Missing field panel results")
    out = dict(
        pdf=str(source.resolve()), pdf_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        test_pages=64, checked_panels=len(result),
        method="Regular lattice of source raster cell centres, depth increasing downward. "
               "Locate P1 triangles by centroid search and solve barycentric coordinates on the original mesh. "
               "Exclude points near walls. Use source float64 terminal predictions minus independent FEM for signed errors.",
        display_limits=SHARED_LIMITS.tolist(),all_source_extrema=np.stack((low,high),axis=1).tolist(),
        pdf_check="Register the 14 actual embedded RGB images to labelled paper positions. Compare each probe "
                  "to its source colormap RGB, then rasterize the complete page at 325 dpi and compare its composited "
                  "pixel to the source-derived 3×3 neighbourhood color envelope. Near-uniform checks have source "
                  "variation at most 2 per 8-bit channel.",
        pass_tolerance_rgb=dict(embedded_absolute=1,composited_envelope_excess=2,near_uniform_absolute=3),
        checked_material_points=sum(row["tested_material_points"] for row in result),
        checked_near_uniform_points=sum(row["near_uniform_points"] for row in result),
        worst_embedded_absolute_rgb=max(row["embedded_max_rgb_error"] for row in result),
        worst_composited_envelope_excess=max(row["composited_max_envelope_excess"] for row in result),
        worst_near_uniform_absolute_rgb=max(row["near_uniform_max_rgb_error"] for row in result),
        minimum_distinct_colors_per_panel=min(row["distinct_reference_colors"] for row in result),
        panels=result)
    output.write_text(json.dumps(out,indent=2)+"\n")
    print({k:v for k,v in out.items() if k.startswith(("worst_","checked_","minimum_"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.index, args.pdf, args.output)
