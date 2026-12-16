"""Redraw the two channel field figures from the final natural-wall prediction bank."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz
from ml_collections import ConfigDict
import numpy as np
from PIL import Image

from examples.channel_nsch2d.problem import walls
from scripts.check_channel_heldout64 import check_panels
from scripts.check_channel_midpass_overlay import check_color, check_png_front, check_strokes, image_samples, pdf_frames
from scripts.prepare_ranked_main_fields import error, select
from scripts.render_channel_prediction_extension import COMPANION_MM, ROOT, draw_grid, read
from scripts.render_channel_ranked24 import MAIN_INDICES, TIMES, digest
from scripts.render_channel_terminal_gallery import write_rows
from scripts.render_ranked_main_figures import render_ranked_fields


COVERAGE = ROOT / "assets/pino-case-coverage"
OUTPUT = ROOT / "assets/channel-natural64"
MAIN = "channel-natural-ranked64"
GALLERY = "channel-natural-midpass24"


def verify_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed input: {path}")


def verify_figure(stage, stem, labels, panels):
    with fitz.open(stage / f"{stem}.pdf") as pdf:
        page = pdf[0]
        if (len(pdf) != 1 or len(page.get_image_info()) < panels
                or not set(labels).issubset(page.get_text().splitlines())):
            raise ValueError(f"Incomplete panels or text in {stem}")
        for xref, _, kind, name, *_ in page.get_fonts():
            if (kind == "Type3" or not any(font in name for font in ("Helvetica", "DejaVuSans-Oblique"))
                    or not pdf.extract_font(xref)[3]):
                raise ValueError(f"Unexpected font {name} in {stem}")
    with Image.open(stage / f"{stem}.png") as preview:
        return list(preview.size)


def audit_gallery(stage, labels, coords, predictions, targets, palette):
    """Read back all published overlays against the original prediction and FEM arrays."""
    with Image.open(stage / f"{GALLERY}.png") as preview:
        png = np.asarray(preview.convert("RGB"))
    lut = np.array(read(ROOT / palette)["colors"][::-1])
    distances, pixels, color_errors = [], [], []
    with fitz.open(stage / f"{GALLERY}.pdf") as doc:
        page = doc[0]
        masks = {im[0]: im[1] for im in page.get_images()}
        expected = []
        for (frame, image, strokes), xy, predicted, target in zip(
            pdf_frames(page, labels, centered=True), coords, predictions, targets, strict=True
        ):
            value = np.linalg.norm(predicted.astype(float) - target) / np.linalg.norm(target.astype(float))
            mantissa, exponent = f"{value:.2e}".split("e")
            expected.append(f"Rel. L2 = {mantissa} × 10{int(exponent)}".replace("-", "−"))
            rgb, _ = image_samples(doc, image, masks)
            color_errors.append(check_color(frame, image, rgb, xy, predicted, lut))
            _, distance = check_strokes(frame, strokes, xy.reshape(96, 40, 2), target.reshape(96, 40))
            distances.append(distance)
            pixels.append(check_png_front(png, np.array([page.rect.width, page.rect.height]), strokes, dashed=True))
        if [s for s in page.get_text().splitlines() if s.startswith("Rel.")] != expected:
            raise ValueError("Printed channel errors differ from the instantaneous 3,840-point FEM comparison")
    return dict(max_fem_contour_vertex_distance=max(distances), max_png_front_distance_pixels=max(pixels),
                max_pino_node_rgb_error_levels=max(color_errors))


def render():
    study = read(ROOT / "artifacts/channel_natural_neumann20k.json")
    report_path = Path(study["study_root"]) / "final64/heldout64.json"
    verify_file(report_path, study["evidence_sha256_relative_to_study"]["final64/heldout64.json"])
    ev = read(report_path)
    for key in ("checkpoint", "config", "prediction_archive"):
        sha_key = "prediction_sha256" if key == "prediction_archive" else f"{key}_sha256"
        verify_file(ev[key], ev[sha_key])
    if ev["checkpoint_sha256"] != study["checkpoint_sha256"] or ev["final_step"] != 20000 or ev["heldout_overlap"]:
        raise ValueError("Unexpected checkpoint or held-out sample overlap")
    c = ConfigDict(read(ev["config"]))
    style_file = ROOT / "artifacts/channel_main_figure_icefire_r.json"
    spec = {**read(style_file), "checkpoint": ev["checkpoint"], "config": ev["config"]}
    plan_file = COVERAGE / "channel-test64.json"
    plan = read(plan_file)["new_geometries"]
    reference_manifest = ROOT / "artifacts/channel_three_method64.json"
    references = read(reference_manifest)["references"]
    with np.load(ev["prediction_archive"], allow_pickle=False) as bank:
        ids, numbers, coords, amplitudes = [bank[k] for k in ("ids", "sample_numbers", "points", "amplitudes")]
        phase = bank["fields"][..., 0].copy()
        np.testing.assert_array_equal(bank["times"], TIMES)
    np.testing.assert_array_equal(numbers, np.arange(1, 65))
    np.testing.assert_array_equal(ids, [g["draw_id"] for g in plan])
    np.testing.assert_array_equal(amplitudes, [g["coefficients"] for g in plan])
    if phase.shape != (64, 13, 3840) or not spec["style"]["limits"][0] <= phase.min() <= phase.max() <= spec["style"]["limits"][1]:
        raise ValueError("Unexpected bank shape or phase outside shared color range")
    records, targets, rows = [], [], []
    for i, (source, case) in enumerate(zip(references, ev["cases"], strict=True)):
        number, draw = int(numbers[i]), int(ids[i])
        if (number, draw) != (source["sample_number"], source["draw_id"]) or (number, draw) != (case["sample_number"], case["draw_id"]):
            raise ValueError(f"Reference or score order changed at sample {number}")
        for key in ("source", "gate"):
            verify_file(source[key], source[f"{key}_sha256"])
        if read(source["gate"])["status"] != "passed":
            raise ValueError(f"Unqualified FEM reference for sample {number}")
        with np.load(source["source"], allow_pickle=False) as fem:
            for key, expected in (("points", coords[i]), ("amplitudes", amplitudes[i]), ("time", TIMES)):
                np.testing.assert_array_equal(fem[key], expected)
            target = fem["fields"][..., 0].copy()
        score = error(phase[i], target)
        np.testing.assert_allclose(score, case["norms"]["phi"]["error"], rtol=1e-12, atol=0)
        records.append(dict(index=draw, error=score))
        at_times = [error(p, r) for p, r in zip(phase[i], target, strict=True)]
        rows.append(dict(sample_number=number, draw_id=draw, phase_relative_l2=score,
                         terminal_phase_relative_l2=at_times[-1], t4_phase_relative_l2=at_times[8],
                         **{f"phase_relative_l2_t{t:g}": e for t, e in zip(TIMES, at_times, strict=True)}))
        targets.append(target)
    for rank, row in enumerate(sorted(rows, key=lambda row: (row["phase_relative_l2"], row["draw_id"])), start=1):
        row.update(rank=rank, main_figure_role="")
    mean = float(np.mean([r["error"] for r in records]))
    np.testing.assert_allclose(mean * 100, study["heldout_statistics"]["phi"]["candidate_mean_pct"], rtol=1e-12)
    frames = list(MAIN_INDICES)
    selected, panels, ranks = select(records), [], []
    for rank, row in zip((1, 32, 64), selected, strict=True):
        i = int(np.flatnonzero(ids == row["index"]).item())
        predicted = phase[i, frames].reshape(5, 96, 40)
        target = targets[i][frames].reshape(5, 96, 40)
        if not np.all((target.min(axis=(1, 2)) < 0) & (target.max(axis=(1, 2)) > 0)):
            raise ValueError(f"Missing FEM zero interface on main panel for draw {ids[i]}")
        row["panel_errors"] = [error(p, r) for p, r in zip(predicted, target, strict=True)]
        rows[i]["main_figure_role"] = row["rank_label"]
        ranks.append(dict(rank=rank, role=row["rank_label"], sample_number=int(numbers[i]),
                          draw_id=int(ids[i]), phase_relative_l2=row["error"], panel_relative_l2=row["panel_errors"]))
        row["rank_label"] += f" {numbers[i]:02d}"
        x, y = coords[i].reshape(96, 40, 2).transpose(2, 0, 1)
        wx = np.linspace(0, c.geometry.length, spec["wall_plot_points"])
        wb, wt = walls(wx, amplitudes[i], c, xp=np)
        panels.append(dict(x=x, y=y, p=predicted, r=target, wx=wx, wb=wb, wt=wt,
                           extent=[c.geometry.length, c.geometry.height]))
    gallery_manifest = COVERAGE / "channel-midpass24-fem-overlay.json"
    frozen = read(gallery_manifest)
    gallery_ids = [s["draw_id"] for s in frozen["sources"]]
    np.testing.assert_array_equal(gallery_ids, ids[:24])
    numbers24 = [s["sample_number"] for s in frozen["sources"]]
    np.testing.assert_array_equal(numbers24, numbers[:24])
    t = frozen["model_time"]
    j = int(np.flatnonzero(TIMES == t).item())
    if t != 4 or j != 8:
        raise ValueError("Expected the original t = 4 channel snapshot")
    panel_errors = [row["t4_phase_relative_l2"] for row in rows[:24]]
    normalized = (TIMES[frames] / TIMES[-1]).tolist()
    labels24 = [f"Sample {n}" for n in numbers24]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as dirname:
        stage = Path(dirname)
        result = render_ranked_fields("channel", stage, spec, records, selected, panels, normalized, TIMES.tolist())
        for suffix, name in result["outputs"].items():
            Path(name).replace(stage / f"{MAIN}.{suffix}")
        target24 = [r[j] for r in targets[:24]]
        _, contours = draw_grid(stage, GALLERY, spec, c, ids[:24], amplitudes[:24], coords[:24], phase[:24, j],
                                t, labels=labels24, fem_phases=target24, panel_errors=panel_errors)
        # Match each newly drawn contour to the same geometry's frozen, independent FEM contour.
        for paths, source in zip(contours, frozen["sources"], strict=True):
            for path, old in zip(paths, source["zero_phase_paths_xy"], strict=True):
                np.testing.assert_allclose(path, old, rtol=0, atol=1e-12)
        ranked_size = verify_figure(stage, MAIN, [r["rank_label"] for r in selected] +
                                    [f"t* = {value:.2f}" for value in normalized], 15)
        gallery_size = verify_figure(stage, GALLERY, [*labels24, "φ"], 24)
        main_vertex_error = check_panels(stage / f"{MAIN}.pdf", [
            (r["role"], r["sample_number"], references[r["sample_number"] - 1]["source"]) for r in ranks
        ], coords)
        gallery_check = audit_gallery(stage, labels24, coords[:24], phase[:24, j], target24, spec["style"]["cmap_file"])
        write_rows(stage / f"{MAIN}.csv", rows)
        filenames = [*(f"{stem}.{ext}" for stem in (MAIN, GALLERY) for ext in ("pdf", "png")), f"{MAIN}.csv"]
        receipt = dict(
            command="OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_channel_natural_fields",
            seed=ev["seed"], step=ev["final_step"], checkpoint=ev["checkpoint"], checkpoint_sha256=ev["checkpoint_sha256"],
            config=ev["config"], config_sha256=ev["config_sha256"], predictions=ev["prediction_archive"],
            predictions_sha256=ev["prediction_sha256"], reference_manifest=str(reference_manifest.relative_to(ROOT)),
            reference_manifest_sha256=digest(reference_manifest), reference="Independently refined, fine BDF2 mixed FEM",
            plan=str(plan_file.relative_to(ROOT)), gallery_selection=str(gallery_manifest.relative_to(ROOT)),
            saved_times=TIMES.tolist(), query_shape=[96, 40], phase_limits=spec["style"]["limits"],
            cmap=spec["style"]["cmap"], font=spec["style"]["font_file"], math_font=spec["style"]["math_italic_font_file"],
            numpy=result["numpy_version"], matplotlib=result["matplotlib_version"],
            outputs={name: digest(stage / name) for name in filenames},
            ranked=dict(stem=MAIN, count=64, mean_phase_relative_l2=mean, selected=ranks, times=TIMES[frames].tolist(),
                        mean_terminal_phase_relative_l2=float(np.mean([row["terminal_phase_relative_l2"] for row in rows])),
                        mean_t4_phase_relative_l2=float(np.mean([row["t4_phase_relative_l2"] for row in rows])),
                        max_fem_contour_vertex_distance=main_vertex_error,
                        ranking="Ascending equal-node phase relative L2 over all 13 times, draw ID tie-break",
                        field="PINO phase, Gouraud shading on original points; dashed white FEM zero phase",
                        normalized_times=normalized, figure_mm=result["style"]["figure_mm"], png_size=ranked_size),
            gallery=dict(stem=GALLERY, time=t, normalized_time=t / TIMES[-1], sample_numbers=numbers24, draw_ids=gallery_ids,
                         field="PINO phase at original points extended to walls with a dashed white FEM zero contour",
                         fem_contours_per_sample=[len(paths) for paths in contours],
                         readback=gallery_check,
                         panel_metric="Equal-point relative L2 of PINO phase against FEM on the 3,840 original queries at t = 4",
                         t4_phase_relative_l2=panel_errors,
                         figure_mm=COMPANION_MM, png_size=gallery_size),
        )
        record = "channel-natural-fields.json"
        (stage / record).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        for filename in [*filenames, record]:
            (stage / filename).replace(OUTPUT / filename)


if __name__ == "__main__":
    render()
