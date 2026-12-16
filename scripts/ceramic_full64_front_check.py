"""Check the sampled terminal phase fields, fitted particle masks and editable PDF."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import fitz
import matplotlib as mpl
import numpy as np


def check(directory):
    receipt = json.loads((directory / "front_figure.json").read_text())
    cases = json.loads(Path(receipt["geometry_source"]).read_text())["cases"]
    ids = sorted(c["index"] for c in cases)
    if ids != list(range(64)) or receipt["sampling_seed"] != 42:
        raise ValueError("Expected the seed-42 draw from all 64 test cases")
    expected = np.random.default_rng(42).choice(ids, size=24, replace=False).tolist()
    with (directory / "front_samples.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    pairs = [(int(r["display_sample"]), int(r["test_id"])) for r in rows]
    panels = receipt["panels"]
    if pairs != list(enumerate(expected, 1)) or pairs != [(p["display_sample"], p["test_id"]) for p in panels]:
        raise ValueError("The panel order and original test IDs must reproduce the random draw")
    ranked, = [r for r in json.loads(Path(receipt["publication"]).read_text())["rows"]
               if r["example"] == "particle_corrosion2d"]
    checkpoint = Path(ranked["checkpoint"])
    if (str(checkpoint) != receipt["checkpoint"] or ranked["checkpoint_sha256"] != receipt["checkpoint_sha256"]
            or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != receipt["checkpoint_sha256"]):
        raise ValueError("The companion does not use the ranked model weights")
    scores = {r["id"]:r["terminal"] for r in ranked["scores"]}

    with fitz.open(directory / "ceramic_fronts24.pdf") as doc:
        page = doc[0]
        images = page.get_image_info(xrefs=True)
        if len(doc) != 1 or len(images) != 25:
            raise ValueError("Expected 24 phase fields and one colorbar")
        np.testing.assert_allclose([page.rect.width, page.rect.height], np.array([170, 96])*72/25.4,
                                   atol=2e-4, rtol=0)
        labels = page.get_text().splitlines()
        if labels[:28] != [f"Sample {i}" for i in range(1, 25)] + ["0.0", "0.5", "1.0", "φ"]:
            raise ValueError("Unexpected sample labels, legend or phase limits")
        lines = [line for b in page.get_text("dict")["blocks"] if b["type"] == 0 for line in b["lines"]]
        error_boxes = [fitz.Rect(line["bbox"]) for line in lines if line["spans"][0]["text"].startswith("Rel.")]
        spans = [span for line in lines for span in line["spans"]]
        sizes = sorted({s["size"] for s in spans})
        if min(sizes) < 5 or max(sizes) > 7 or any(not page.rect.contains(fitz.Rect(s["bbox"])) for s in spans):
            raise ValueError("Unexpected typography or clipped text")
        fonts = page.get_fonts()
        names = sorted({f[3].split("+")[-1] for f in fonts})
        if names != ["DejaVuSans-Oblique", "Helvetica"] or any(not doc.extract_font(f[0])[3] for f in fonts):
            raise ValueError("Missing embedded Helvetica or italic math font")

        drawings = page.get_cdrawings()
        contours = [p for p in drawings if p["type"] == "s" and p["dashes"] != "[] 0"]
        masks = [p for p in drawings if p["type"] == "fs" and
                 np.allclose(p["fill"], mpl.colors.to_rgb(receipt["particle_color"]))]
        if len(contours) != 24 or len(masks) != 144:
            raise ValueError("Expected one dashed FEM contour path and six fitted masks per panel")
        # Check the PDF's embedded field pixels against native P1 nodal colors.
        # Restrict probes to the two plateaus, away from rapidly varying fronts.
        checks = 0
        metrics = []
        for p, image, contour, error_box in zip(panels, images[:-1], contours, error_boxes, strict=True):
            area = fitz.Rect(image["bbox"]) + (-1, -1, 1, 1)
            if error_box.y0 <= area.y1 or not (area.x0 <= error_box.x0 < error_box.x1 <= area.x1):
                raise ValueError(f"Misplaced phase error on ID {p['test_id']}")
            if not area.contains(fitz.Rect(contour["rect"])) or sum(area.contains(fitz.Rect(m["rect"])) for m in masks) != 6:
                raise ValueError(f"Misplaced interface or particle on ID {p['test_id']}")
            pix = fitz.Pixmap(doc, image["xref"])
            rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
            for key in ("reference", "prediction"):
                if hashlib.sha256(Path(p[key]).read_bytes()).hexdigest() != p[key+"_sha256"]:
                    raise ValueError(f"Changed {key} on ID {p['test_id']}")
            if Path(p["prediction"]) != checkpoint.parent / f"prediction_{p['test_id']:03d}.npz":
                raise ValueError(f"Wrong source checkpoint on ID {p['test_id']}")
            with np.load(p["prediction"]) as data:
                xy = data["points"] / [1, .6]
                phi = data["prediction"][-1, :, 0]
            with np.load(p["reference"]) as data:
                np.testing.assert_allclose(data["physical_time"][-1], 350, atol=1e-12, rtol=0)
                truth = data["fields"][-1, :, 0].astype(np.float64)
            metrics.append(np.sqrt(np.sum((phi - truth)**2) / np.sum(truth**2)))
            interior = ((xy > .03) & (xy < .97)).all(axis=1)
            for plateau in (phi < .01, phi > .99):
                keep = plateau & interior
                x, y = (xy[keep]*[pix.width, pix.height]).astype(int).T
                errors = np.abs(rgb[y, x, :3] - mpl.colormaps["coolwarm"](phi[keep])[:, :3]*255)
                if not len(errors) or np.median(errors.max(axis=1)) > 5:
                    raise ValueError(f"Phase colors disagree with original field on ID {p['test_id']}")
                checks += len(errors)

        np.testing.assert_allclose([float(r["phase_relative_l2"]) for r in rows], metrics, rtol=1e-13, atol=0)
        np.testing.assert_allclose([p["phase_relative_l2"] for p in panels], metrics, rtol=1e-13, atol=0)
        target = np.array([scores[i] for i in expected])
        np.testing.assert_allclose(target, metrics, rtol=0, atol=1e-14)
        for error, printed in zip(metrics, labels[28:], strict=True):
            mantissa, exponent = f"{error:.2e}".split("e")
            if printed != f"Rel. L2 = {mantissa} × 10{int(exponent)}".replace("-", "−"):
                raise ValueError(f"Incorrect phase-error label {printed}")
        for old, new in (("Sample 24", "Panel 24"), ("φ", "ψ")):
            matches = page.search_for(old)
            if len(matches) != 1:
                raise ValueError(f"Could not identify a unique text label for {old}")
            rect = matches[0]
            page.add_redact_annot(rect, fill=(1, 1, 1))
            page.apply_redactions(images=0, graphics=0)
            page.insert_text((rect.x0, rect.y1-1.4), new, fontname="CheckHelvetica",
                             fontfile=receipt["font"], fontsize=6)
        with fitz.open(stream=doc.tobytes(), filetype="pdf") as changed:
            if any(not changed[0].search_for(text) for text in ("Panel 24", "ψ")):
                raise ValueError("PDF text editing check failed")
    result = dict(test_count=len(ids), sampling_seed=42, selected_test_ids=expected,
                  checkpoint_sha256=ranked["checkpoint_sha256"], validated_field_files=2*len(metrics),
                  terminal_mean=float(np.mean(metrics)), max_terminal_difference=float(np.max(np.abs(target-metrics))),
                  number_of_fields=24, plateau_color_probes=checks, dashed_fem_paths=len(contours),
                  fitted_particle_masks=len(masks), pdf_fixed_dimensions_mm=[170, 96],
                  validated_phase_errors=len(metrics), fonts=names, point_sizes=sizes,
                  pdf_edit_test="Replaced Sample 24 and φ on an in-memory copy and reopened it.")
    (directory / "front_validation.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    check(parser.parse_args().output)
