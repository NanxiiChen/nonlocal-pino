"""Independently check all fitted gaps with GEOS and inspect the 24-front PDF."""
import argparse
import csv
import ctypes
from itertools import combinations
import json
from pathlib import Path
import re

import fitz
import numpy as np

from examples.particle_corrosion2d.geometry import boundary


def geometry_check(directory):
    selection = json.loads((directory/"front_selection.json").read_text())
    study = json.loads(Path(selection["geometry_source"]).read_text())
    with (directory/"front_selection.csv").open() as rows:
        selected = {int(r["test_id"]):r for r in csv.DictReader(rows)}
    geos = ctypes.CDLL("libgeos_c.so.1")
    pointer = ctypes.c_void_p

    def bind(name, signature, result):
        symbol = getattr(geos,name)
        symbol.argtypes = signature
        symbol.restype = result
        return symbol

    context = bind("GEOS_init_r",[],pointer)()
    reader = bind("GEOSWKTReader_create_r",[pointer],pointer)(context)
    read = bind("GEOSWKTReader_read_r",[pointer,pointer,ctypes.c_char_p],pointer)
    measure = bind("GEOSDistance_r",[pointer,pointer,pointer,ctypes.POINTER(ctypes.c_double)],ctypes.c_int)
    destroy = bind("GEOSGeom_destroy_r",[pointer,pointer],None)
    records = []
    for case in study["cases"]:
        shapes = []
        for particle in case["geometry"]["particles"]:
            pts = boundary(particle,np.linspace(0,2*np.pi,256,endpoint=False))[0]
            ring = np.vstack((pts,pts[0]))
            text = "POLYGON (("+",".join(f"{x:.17g} {y:.17g}" for x,y in ring)+"))"
            shapes.append(read(context,reader,text.encode()))
        gaps = []
        for i,j in combinations(range(6),2):
            distance = ctypes.c_double()
            if measure(context,shapes[i],shapes[j],ctypes.byref(distance)) != 1:
                raise ValueError(f"GEOS polygon measurement failed on ID {case['index']}")
            gaps.append((50*distance.value,i,j))
        gap,i,j = min(gaps)
        test_id = case["index"]
        r = selected[test_id]
        error = abs(gap-float(r["min_surface_gap_um"]))
        if error >= 1e-12 or (i,j) != (int(r["first_particle_0based"]),int(r["second_particle_0based"])):
            raise ValueError(f"Closest particle result differs on ID {test_id}")
        records.append((gap,test_id,error))
        for shape in shapes:
            destroy(context,shape)
    bind("GEOSWKTReader_destroy_r",[pointer,pointer],None)(context,reader)
    bind("GEOS_finish_r",[pointer],None)(context)
    rank = sorted(records)
    display = []
    for group in range(4):
        by_id = sorted(row[1] for row in rank[16*group:16*group+16])
        display.append([by_id[i] for i in [0,3,6,9,12,15]])
    if len(rank) != 64 or display != selection["ids_by_figure_row"]:
        raise ValueError("GEOS selection does not match the frozen four strata")
    return rank,display


def check(directory):
    rank,selection = geometry_check(directory)
    with fitz.open(directory/"ceramic_fronts24.pdf") as doc:
        page = doc[0]
        if len(doc) != 1 or page.get_images():
            raise ValueError("Expected a single vector figure with editable geometry")
        np.testing.assert_allclose([page.rect.width,page.rect.height],np.array([170,98])*72/25.4,
                                   atol=2e-4,rtol=0)
        labels = page.get_text()
        ids = [int(i) for i in re.findall(r"ID\s+(\d{3})",labels)]
        if ids != sum(selection,[]):
            raise ValueError("PDF test ID order disagrees with independent selection")
        if any(s not in labels for s in ("Nonlocal PINO","Local FEM","Ceramic particle","Q1","Q2","Q3","Q4","350 s")):
            raise ValueError("Missing figure labels")
        sizes = sorted({span["size"] for block in page.get_text("dict")["blocks"]
                        for line in block["lines"] for span in line["spans"]})
        fonts = page.get_fonts()
        if not fonts or min(sizes) < 5 or max(sizes) > 7:
            raise ValueError("Unexpected typography")
        if any("Helvetica" not in f[3] or not doc.extract_font(f[0])[3] for f in fonts):
            raise ValueError("Missing embedded Helvetica")
        # Only this in-memory document changes. Both replacement labels must
        # retain extractable characters after re-opening a serialized copy.
        for old,new in (("ID 003","ID 999"),("x (µm)","x (mm)")):
            matches = page.search_for(old)
            if len(matches) != 1:
                raise ValueError(f"Could not identify a unique text label for {old}")
            rect = matches[0]
            page.add_redact_annot(rect,fill=(1,1,1))
            page.apply_redactions(images=0,graphics=0)
            page.insert_text((rect.x0,rect.y1-1.4),new,fontname="helv",fontsize=6)
        with fitz.open(stream=doc.tobytes(),filetype="pdf") as changed:
            labels = changed[0].get_text()
            if "ID 999" not in labels or "x (mm)" not in labels:
                raise ValueError("PDF text editing check failed")
    receipt = dict(
        geometry_check="Independent GEOSDistance on 960 disjoint pairs of closed fitted 256-sided polygons. "
                       "Use the original generator boundary at the fitted contour vertices.",
        validated_ids=len(rank),tested_pairs=960,maximum_gap_disagreement_um=max(r[-1] for r in rank),
        quartile_gap_ranges_um=[[rank[16*i][0],rank[16*i+15][0]] for i in range(4)],
        selected_figures_match=True,pdf_edit_test="Substituted ID 003 and x (µm) in an in-memory PDF copy "
                                                "and reopened the edited text.",
        pdf_fixed_dimensions_mm=[170,98],fonts=["embedded Helvetica CID TrueType"],point_sizes=sizes,
        number_vector_panels=24,pdf_raster_objects=0)
    (directory/"front_validation.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    check(parser.parse_args().output)
