"""Check the exported manuscript, geometry selection, paired data and supplementary PDF."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import fitz
import numpy as np


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(out):
    ids = list(range(64))
    methods = ["nonlocal_replay", "fem_weak", "local_ad"]
    index = read_json(out/"field_index.json")
    errors = read_csv(out/"case_errors.csv")
    keys = {(int(row["test_id"]), row["method"]):row for row in errors}
    require(len(keys) == len(errors) == 192, "Incomplete paired error table")
    diffs = []
    for i, case in enumerate(index["cases"]):
        require(i == case["test_id"], "Unordered or missing ID")
        with np.load(case["reference"]) as data:
            fem = data["fields"].astype(np.float64)
            coords, times = data["points"], data["times"]
            np.testing.assert_allclose(data["physical_time"], np.arange(11)*35, atol=1e-12, rtol=0)
        for method in methods:
            row = keys[i,method]
            with np.load(case["predictions"][method]) as pred:
                np.testing.assert_array_equal(pred["points"],coords)
                np.testing.assert_array_equal(pred["times"],times)
                fields = pred["prediction"].astype(np.float64)
            for k, channel in enumerate(("phi","concentration")):
                norm = 100*np.linalg.norm(fields[...,k]-fem[...,k])/np.linalg.norm(fem[...,k])
                diffs.append(abs(norm-float(row[channel+"_relative_l2_pct"])))
    require(len(diffs)==384 and max(diffs)<1e-9, "Exported norms disagree with the raw fields")
    selection = read_csv(out/"front_selection.csv")
    require(sorted(int(r["test_id"]) for r in selection) == ids, "Missing geometry in selection table")
    ordered = sorted(selection, key=lambda r: (float(r["min_surface_gap_um"]),int(r["test_id"])))
    chosen = []
    for q in range(4):
        ranked = sorted(ordered[16*q:16*q+16],key=lambda r:int(r["test_id"]))
        for j,row in enumerate(ranked):
            expected = j % 3 == 0
            require(int(row["selected"]) == expected and int(row["stratum"]) == q+1,
                    "Front selection differs from the frozen geometry-only rule")
            if expected:
                chosen.append(int(row["test_id"]))
    with fitz.open(out/"ceramic_fronts24.pdf") as doc:
        rendered = re.findall(r"\bID\s+(\d{3})",doc[0].get_text())
        require(sorted(map(int,rendered)) == sorted(chosen), "Front PDF IDs do not match the geometry rule")

    particle = read_csv(out/"particle_flux.csv")
    coverage = read_csv(out/"flux_coverage.csv")
    flux_keys = {(int(r["test_id"]),r["method"]) for r in particle}
    require(len(particle)==256 and flux_keys=={(i,k) for i in ids for k in ["local_FEM",*methods]},
            "Incomplete paired wall table")
    require(sorted(int(r["test_id"]) for r in coverage) == ids, "Missing reconstruction status")
    require(all(r["passed"]=="True" and not r["reason"] for r in [*coverage,*particle]),
            "Review failed reconstructions in the published coverage/captions")
    for r in particle:
        require(np.isfinite(float(r["flux_rms_um_per_s"])), "Nonfinite flux")
    with fitz.open(out/"ceramic-main.pdf") as doc:
        require(len(doc)==3, "Expected three captioned main figures")
        for page, label in zip(doc, ["64 test geometries", "24 of the 64", "64 of 64"], strict=True):
            require(page.search_for(label) and not page.get_images(), "Caption or vector data missing")
    plotted = read_csv(out/"atlas-index.csv")
    require([int(r["test_id"]) for r in plotted] == ids and
            all(tuple(int(r[k]) for k in ("time_s","fem_field_panels","predicted_field_panels",
                                         "signed_error_panels","particle_loops")) == (350,2,6,6,6)
                for r in plotted), "Unmatched atlas panels or times")
    atlas = out/"ceramic-fields-64.pdf"
    meta = read_json(out/"atlas-provenance.json")
    with atlas.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==meta["pdf_sha256"], "Stale atlas receipt")
    with fitz.open(atlas) as doc:
        require(len(doc)==64, "Atlas page count differs from test size")
        for i,page in enumerate(doc):
            for term in [f"Test ID {i:03d}", "350 s", "Independent FEM", "Nonlocal PINO", "FEM-PINO",
                         "Local AD", "Phase error", "Concentration error","Signed error"]:
                require(page.search_for(term), f"Page {i+1} is missing {term}")
            require(len(page.get_images())>=14, f"Missing physical panels on page {i+1}")
    with fitz.open(out/"particle-wall-flux.pdf") as doc:
        p = doc[0]
        require(not p.get_images() and p.search_for("Reconstructed 64/64"), "Flux figure coverage")
        for s in [s for b in p.get_text("dict")["blocks"] for line in b["lines"] for s in line["spans"]]:
            require("Helvetica" in s["font"] and 4.99 <= s["size"] <= 7.01 and
                    p.rect.contains(fitz.Rect(s["bbox"])), "Flux figure font or text clipping")
    result = dict(test_ids=ids, paired_predictions=192, independently_recomputed_norms=len(diffs),
                  max_norm_difference_pp=float(max(diffs)), front_ids_by_figure_order=chosen,
                  fitted_mesh_points_per_case=read_json(out/"field_summary.json")["node_count_range"],
                  wall_geometry_rows=len(coverage), positive_time_wall_rms_rows=len(particle),
                  wall_failed_or_missing=[], atlas_pages=len(plotted), physical_field_panels=8*len(plotted),
                  signed_error_panels=6*len(plotted), common_terminal_time_seconds=350,
                  manuscript_captioned_pages=3, status="passed")
    (out/"acceptance.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Verified 384 raw field norms, 24 main overlay IDs, 256 wall rows, 64 atlas pages and 3 captions.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    audit(parser.parse_args().output)
