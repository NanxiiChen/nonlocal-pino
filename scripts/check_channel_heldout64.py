"""Independently check the 64-channel trajectories, FEM refinement and published ranking."""
import argparse
import csv
import json
from pathlib import Path

import fitz
import numpy as np
from ml_collections import ConfigDict

from examples.channel_nsch2d.geometry import sample_parameters, with_nominal
from examples.channel_nsch2d.problem import identity
from examples.channel_nsch2d.response_queries import validate_arrays
from scripts.check_channel_midpass_overlay import check_strokes, digest, read
from scripts.render_channel_prediction_extension import query


TIMES = np.arange(13) / 2
FRAMES = (0, 3, 6, 9, 12)
SCORES = ("phase_relative_l2", "terminal_phase_relative_l2", "t4_phase_relative_l2")
FIELDS = {"phi": (0, 1, 0), "velocity": (2, 4, 1), "pressure": (4, 5, 1)}


def require(test, message):
    if not test:
        raise ValueError(message)


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def float32_keys(array):
    return {v.tobytes() for v in np.asarray(array, dtype="<f4").reshape(-1, 16)}


def verify_plan(plan, original_plan, config):
    require(plan["new_geometries"][:24] == original_plan["new_geometries"], "Old draws changed")
    ids = np.array([s["draw_id"] for s in plan["new_geometries"]])
    np.testing.assert_array_equal(ids, np.arange(3, 67))
    np.testing.assert_array_equal(plan["original_test_ids"], np.arange(3))
    values = np.array([s["coefficients"] for s in plan["new_geometries"]])
    for draw, value in zip(ids, values, strict=True):
        seed = np.random.SeedSequence([plan["draw_seed"], plan["draw_namespace"], int(draw)])
        np.testing.assert_array_equal(value, sample_parameters(config, np.random.default_rng(seed)))
    folder = Path(plan["checkpoint"]).parent
    protected = set()
    for name in ("known_inputs.npz", "evaluation_inputs.npz", "reserved_geometries.npz"):
        with np.load(folder / name, allow_pickle=False) as bank:
            protected.update(float32_keys(bank["amplitudes"]))
    online = [json.loads(line)["training_amplitudes"] for line in
              (folder / "online_inputs.jsonl").read_text().splitlines()]
    protected.update(float32_keys(online))
    require(len(online) == plan["rolling_training_draws_checked"] == 798, "Training history changed")
    require(len(protected) == plan["protected_distinct_in_training_precision"] == 818,
            "Protected input bank changed")
    fingerprints = float32_keys(values)
    require(len(fingerprints) == 64 and fingerprints.isdisjoint(protected),
            "Duplicate test geometry or overlap with protected inputs")
    return ids, values


def weights_from_points(points):
    # Every column contains 40 uniformly spaced samples across the local aperture.
    # The physical Jacobian is proportional to that aperture. The constant cancels.
    y = points.reshape(96, 40, 2)[:, :, 1]
    return np.repeat(y[:, -1] - y[:, 0], 40)[None, :, None]


def refinement_max(coarse, fine, weight, checks):
    # Form the spatial relative L2 first, then take the worst saved time.
    result = {}
    for field, (lo, hi, start) in FIELDS.items():
        reference = fine[start:, :, lo:hi]
        error = coarse[start:, :, lo:hi] - reference
        squares = lambda v: np.sum(weight * v ** 2, axis=(1, 2))
        worst = np.max(np.sqrt(squares(error) / squares(reference)))
        np.testing.assert_allclose(worst, checks[field]["maximum_time"], atol=1e-14, rtol=1e-12)
        result[field] = float(worst)
    return result


def verify_case(source, amplitudes, points, predicted, config):
    fine_path, gate_path = Path(source["source"]), Path(source["gate"])
    require(digest(fine_path) == source["source_sha256"] and digest(gate_path) == source["gate_sha256"],
            f"Changed source or gate in {fine_path.parent}")
    gate = read(gate_path)
    local = with_nominal(config, amplitudes)
    expected = json.loads(json.dumps(identity(local)))
    require(gate["status"] == gate["common_queries"]["status"] == "passed"
            and gate["identity"] == expected and gate["reference"] == str(fine_path.resolve()),
            f"Invalid reference qualification in {gate_path}")
    np.testing.assert_array_equal(query(amplitudes, config), points)
    limits = {"phi": config.reference.phase_tolerance, "velocity": config.reference.velocity_tolerance,
              "pressure": config.reference.pressure_tolerance}
    require(gate["limits"] == limits, "Reference tolerances changed")
    grids = (config.reference.coarse_grid, config.reference.fine_grid, config.reference.fine_grid)
    steps = (config.reference.refined_dt, config.reference.dt, config.reference.refined_dt)
    own, common = [], []
    paths = [fine_path.parent / f"bdf-{name}.npz" for name in ("coarse", "time", "fine")]
    require([str(p.resolve()) for p in paths] == gate["paths"], "Refinement sources changed")
    for p, grid, dt in zip(paths, grids, steps, strict=True):
        meta = read(p.with_suffix(".json"))
        require(list(grid) == meta["grid"] and dt == meta["dt"] and meta["time_scheme"] == "bdf2",
                f"Unexpected FEM discretization in {p}")
        np.testing.assert_array_equal(meta["amplitudes"], amplitudes)
        with np.load(p, allow_pickle=False) as arrays:
            require(json.loads(str(arrays["identity_json"])) == expected, f"Physical mismatch in {p}")
            common_args = {k: arrays[k] for k in
                           ("common_query_grid", "common_query_identity", "common_points", "common_fields")}
            require(validate_arrays(common_args, local) == gate["common_queries"]["protocol"],
                    f"Common-query protocol mismatch in {p}")
            np.testing.assert_array_equal(arrays["amplitudes"], amplitudes)
            np.testing.assert_array_equal(arrays["points"], points)
            np.testing.assert_array_equal(arrays["time"], TIMES)
            fields = arrays["fields"]
            require(fields.shape == (13, 3840, 5) and np.isfinite(fields).all(), f"Invalid fields in {p}")
            own.append(fields)
            common.append(common_args["common_fields"])
    diagnostics = read(fine_path.with_suffix(".json"))["diagnostics"]
    np.testing.assert_array_equal([d["time"] for d in diagnostics], TIMES)
    flux = max(abs(d["outlet_flux"] - d["inlet_flux"]) for d in diagnostics)
    wall = max(d["wall_speed_l2"] for d in diagnostics)
    require(flux == gate["maximum_flux_imbalance"] < 1e-8 and wall == gate["maximum_wall_speed_l2"] < 1e-10,
            f"Conservation or no-slip check failed in {fine_path}")
    refinements = {}
    for group, values, xy, checks in (("own", own, points, gate["checks"]),
                                      ("common", common, common_args["common_points"], gate["common_queries"]["checks"])):
        weight = weights_from_points(xy)
        for direction, a in zip(("space", "time"), values[:2], strict=True):
            results = refinement_max(a, values[2], weight, checks[direction])
            for field, val in results.items():
                require(val < limits[field], f"{group} {direction} {field} outside tolerance in {fine_path}")
                refinements[f"{group}_{direction}_{field}"] = val
    phase = own[2][:, :, 0]
    sq = np.sum((predicted - phase) ** 2, axis=1)
    den = np.sum(phase ** 2, axis=1)
    frame = np.sqrt(sq / den)
    return (np.sqrt(sq.sum() / den.sum()), frame[-1], frame[8]), frame, refinements, flux, wall


def check_panels(pdf, records, trajectory):
    with fitz.open(pdf) as doc:
        require(len(doc) == 1, "Ranked PDF must have one page")
        page = doc[0]
        shapes = page.get_cdrawings()
        boxes = [fitz.Rect(d["rect"]) for d in shapes if d["type"] == "f" and len(d["items"]) == 1]
        boxes = sorted((b for b in boxes if b.height > 0 and abs(b.width / b.height - 4) < 1e-4),
                       key=lambda b: (round(b.y0, 3), b.x0))
        require(len(boxes) == 15, "Ranked phase gallery must contain 3 × 5 physical frames")
        all_images = page.get_image_info()
        worst = []
        for row, (label, sample, fine_path) in enumerate(records):
            require(f"{label} {sample:02d}" in page.get_text().splitlines(), f"Missing plot label {label} {sample}")
            with np.load(fine_path, allow_pickle=False) as ref:
                truth = ref["fields"][..., 0]
                grid = ref["points"].reshape(96, 40, 2)
            np.testing.assert_array_equal(grid.reshape(3840, 2), trajectory[sample - 1])
            for col, index in enumerate(FRAMES):
                box = boxes[5 * row + col]
                require(sum(fitz.Rect(im["bbox"]).contains((box.tl + box.br) / 2) for im in all_images) == 1,
                        "Missing corresponding PINO field raster")
                contours = [d for d in shapes if d["type"] == "s" and len(d["items"]) > 2
                            and min(d["color"]) > .99 and box.contains(fitz.Rect(d["rect"]))]
                _, distance = check_strokes(box, contours, grid, truth[index].reshape(96, 40))
                worst.append(distance)
    return max(worst)


def statistics(relative_errors, samples):
    result = {}
    for name, values in zip(("full_trajectory", "terminal", "midpass"), relative_errors.T, strict=True):
        result[name] = dict(mean_pct=100 * np.mean(values), median_pct=100 * np.median(values),
                            min_pct=100 * np.min(values), max_pct=100 * np.max(values),
                            min_sample=int(samples[np.argmin(values)]), max_sample=int(samples[np.argmax(values)]))
    return result


def audit(coverage, ranked_dir, output):
    start = read(coverage / "channel-test-extension.json")
    plan = read(coverage / "channel-test64.json")
    old = read(coverage / "channel-ranked24.json")
    current = read(ranked_dir / "channel-ranked64.json")
    config = ConfigDict(read(plan["config"]))
    require(plan["checkpoint"] == start["checkpoint"] == old["checkpoint"] == current["checkpoint"],
            "Inconsistent checkpoint path")
    require(digest(plan["checkpoint"]) == old["checkpoint_sha256"] == current["checkpoint_sha256"],
            "Frozen weights changed")
    draws, amplitudes = verify_plan(plan, start, config)
    final_csv = rows(ranked_dir / "channel-ranked64.csv")
    old_csv = rows(coverage / "channel-ranked24.csv")
    samples = np.arange(1, 65)
    np.testing.assert_array_equal(samples, [int(r["sample_number"]) for r in final_csv])
    np.testing.assert_array_equal(draws, [int(r["draw_id"]) for r in final_csv])
    np.testing.assert_array_equal(draws, [r["draw_id"] for r in current["sources"]])
    case_columns = (*SCORES, *(f"phase_relative_l2_t{t:g}" for t in TIMES))
    for r, original in zip(final_csv[:24], old_csv, strict=True):
        for column in case_columns:
            require(float(r[column]) == float(original[column]), f"Reused score changed for {r['draw_id']}")
    for retained, original in zip(current["sources"][:24], old["sources"], strict=True):
        for k in ("source", "source_sha256", "gate", "gate_sha256"):
            require(retained[k] == original[k], f"Reused FEM changed for draw {original['draw_id']}")
    for manifest in (old, current):
        require(digest(manifest["prediction_archive"]) == manifest["prediction_sha256"], "Prediction archive changed")
    with np.load(current["prediction_archive"], allow_pickle=False) as now, np.load(old["prediction_archive"]) as prior:
        for key in ("ids", "points", "phase", "amplitudes"):
            np.testing.assert_array_equal(now[key][:24], prior[key])
        np.testing.assert_array_equal(now["times"], TIMES)
        np.testing.assert_array_equal(now["ids"], draws)
        np.testing.assert_array_equal(now["amplitudes"], amplitudes)
        preds, coords = now["phase"], now["points"]
    require(preds.shape == (64,13,3840) and np.isfinite(preds).all() and coords.shape == (64,3840,2),
            "Incomplete prediction fields")
    errors, all_checks = [], []
    for source, case, a, xy, pred in zip(current["sources"], final_csv, amplitudes, coords, preds, strict=True):
        metrics, frame_errors, checks, flux, wall = verify_case(source, a, xy, pred, config)
        recorded = [float(case[k]) for k in case_columns]
        np.testing.assert_allclose(np.r_[metrics, frame_errors], recorded, rtol=2e-13, atol=1e-15)
        errors.append(metrics)
        all_checks.append(dict(**checks, flux_imbalance=flux, wall_no_slip_l2=wall))
    errors = np.array(errors)
    order = np.lexsort((draws, errors[:,0]))
    selected = []
    for rank, item, role in zip((1,32,64), current["selected"], ("Best","Middle","Worst"), strict=True):
        idx = order[rank - 1]
        require((item["role"], item["rank"], item["sample_number"], item["draw_id"]) ==
                (role, rank, samples[idx], draws[idx]), "Rank selection does not match the 64 raw trajectories")
        selected.append((role, samples[idx], current["sources"][idx]["source"]))
    worst_vertex = check_panels(ranked_dir / "channel-ranked64.pdf", selected, coords)
    stats = {k: statistics(errors[sel], samples[sel]) for k, sel in
             (("original_24", slice(24)), ("new_40", slice(24,64)), ("all_64", slice(None)))}
    cohort = read(current["cohort_gate"])
    np.testing.assert_array_equal(cohort["passed"], draws)
    require(not cohort["failed"], "Incomplete cohort qualification")
    report = dict(status="passed", sample_count=64, original_sample_numbers=[1,24], new_sample_numbers=[25,64],
                  checkpoint_sha256=current["checkpoint_sha256"], frozen_plan_sha256=digest(coverage / "channel-test64.json"),
                  prediction_sha256=current["prediction_sha256"], prediction_archive=current["prediction_archive"],
                  distinct_test_draws=64, compared_training_refreshes=798, distinct_protected_inputs=818,
                  overlaps_in_float32=0, verified_refinement_triples=64, verified_fem_trajectories=192,
                  saved_times=TIMES.tolist(), phase_query_points_per_case=3840, native_phase_values_checked=int(preds.size),
                  refinement_maximum_over_cases={k:max(case[k] for case in all_checks) for k in all_checks[0]},
                  statistics=stats, accepted_ranks=[{"role":r,"sample_number":int(n)} for r,n,_ in selected],
                  verified_FEM_contour_panels=15, maximum_PDF_vertex_error_model_units=worst_vertex,
                  ranked_pdf_sha256=digest(ranked_dir / "channel-ranked64.pdf"),
                  ranked_csv_sha256=digest(ranked_dir / "channel-ranked64.csv"),
                  cohort_record=str(current["cohort_gate"]),
                  original_FEM_elapsed_seconds=read(old["cohort_gate"])["seconds"],
                  extension_FEM_elapsed_seconds=cohort["seconds"],
                  inference_receipt=current["prediction_receipt"])
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--ranked-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.coverage, args.ranked_dir, args.output)
    print(json.dumps(result["statistics"], indent=2))
