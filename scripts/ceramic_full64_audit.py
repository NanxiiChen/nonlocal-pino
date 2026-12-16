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
    selection = read_csv(out/"front_samples.csv")
    chosen = np.random.default_rng(42).choice(ids, size=24, replace=False).tolist()
    require([(int(r["display_sample"]), int(r["test_id"])) for r in selection] == list(enumerate(chosen, 1)),
            "Sample mapping differs from the seed-42 random draw")
    # The companion uses the featured fixed-library checkpoint on the same 64 FEM meshes.
    gallery = read_json(out/"front_figure.json")
    ranked, = [r for r in read_json(Path(gallery["publication"]))["rows"] if r["example"] == "particle_corrosion2d"]
    require(ranked["checkpoint_sha256"] == gallery["checkpoint_sha256"] !=
            index["methods"]["nonlocal_replay"]["checkpoint_sha256"], "Unexpected comparison or gallery checkpoint")
    run = Path(ranked["checkpoint"]).parent
    for panel, i in zip(gallery["panels"], chosen, strict=True):
        require(panel["test_id"] == i and panel["reference"] == index["cases"][i]["reference"] and
                Path(panel["prediction"]) == run/f"prediction_{i:03d}.npz",
                "The sampled fields must pair the ranked predictions with the same FEM reference")
    phase_errors = []
    hashes = {int(r["test_id"]):r["reference_sha256"] for r in read_csv(out/"field_alignment.csv")}
    for i, case in enumerate(index["cases"]):
        with Path(case["reference"]).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == hashes[i], "Reference archive mismatch")
        with np.load(run/f"prediction_{i:03d}.npz") as pred, np.load(case["reference"]) as ref:
            np.testing.assert_array_equal(pred["times"], ref["times"])
            np.testing.assert_array_equal(pred["points"], ref["points"])
            p, r = pred["prediction"][..., 0].astype(np.float64), ref["fields"][..., 0].astype(np.float64)
        phase_errors.append([np.linalg.norm(p-r)/np.linalg.norm(r),
                             np.linalg.norm(p[-1]-r[-1])/np.linalg.norm(r[-1])])
    require([s["id"] for s in ranked["scores"]] == ids, "Expected all 64 ranked test scores")
    table = np.array([[s["pooled"], s["terminal"]] for s in ranked["scores"]])
    np.testing.assert_allclose(phase_errors, table, rtol=0, atol=1e-14)
    with fitz.open(out/"ceramic_fronts24.pdf") as doc:
        rendered = re.findall(r"\bSample\s+(\d+)", doc[0].get_text())
        require(list(map(int, rendered)) == list(range(1, 25)), "Incorrect PDF sample labels")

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
            require(page.search_for(label) and len(page.get_images()) == (25 if page.number == 1 else 0),
                    "Caption or field data missing")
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
                  comparison_checkpoint_sha256=index["methods"]["nonlocal_replay"]["checkpoint_sha256"],
                  front_checkpoint_sha256=gallery["checkpoint_sha256"], ranked_phase_scores_verified=table.size,
                  ranked_phase_max_difference=float(np.max(np.abs(table-phase_errors))),
                  ranked_phase_means=dict(zip(("pooled", "terminal"), np.mean(phase_errors, axis=0).tolist())),
                  max_norm_difference_pp=float(max(diffs)), front_ids_by_figure_order=chosen,
                  fitted_mesh_points_per_case=read_json(out/"field_summary.json")["node_count_range"],
                  wall_geometry_rows=len(coverage), positive_time_wall_rms_rows=len(particle),
                  wall_failed_or_missing=[], atlas_pages=len(plotted), physical_field_panels=8*len(plotted),
                  signed_error_panels=6*len(plotted), common_terminal_time_seconds=350,
                  manuscript_captioned_pages=3, status="passed")
    (out/"acceptance.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Verified 384 comparison norms, 128 ranked scores, 24 gallery IDs, 256 wall rows, 64 atlas pages and 3 captions.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    audit(parser.parse_args().output)
