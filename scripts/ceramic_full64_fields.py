"""Align the original Ceramic 20k fields by test ID and compute both component errors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


MANIFEST = Path("artifacts/ceramic_component_comparison_figures.json")
METHODS = ("nonlocal_replay", "fem_weak", "local_ad")
IDS = list(range(64))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def keyed(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key} in source")
    return result


def geometry_key(geometry):
    return json.dumps(geometry, sort_keys=True, separators=(",", ":"))


def make_index(output):
    publication = read(MANIFEST)
    sources = read(publication["source_selection"])
    ref_info = sources["reference"]
    manifest = Path(ref_info["manifest"])
    reference = read(manifest)
    cohort = read(reference["cohort"])
    reference_cases = keyed(reference["cases"], "index")
    arms = keyed(publication["arms"], "key")
    if (set(arms) != set(METHODS) or sorted(reference_cases) != IDS or
            ref_info["sample_ids"] != IDS or reference["count"] != len(IDS) or
            ref_info["channels"] != ["phi", "c"] or reference["backend"] != "local_p1_lumped_fem" or
            publication["checkpoint_step"] != 20000 or publication["test_samples"] != len(IDS) or
            cohort["status"] != "frozen_before_solves_and_inference" or
            cohort["training_geometry_overlap"] or cohort["old_development_overlap"]):
        raise ValueError("The archived test cohort or original 20k comparison does not match")
    test_geometries = {geometry_key(reference_cases[i]["geometry"]) for i in IDS}
    if len(test_geometries) != len(IDS) or cohort["geometries"] != [reference_cases[i]["geometry"] for i in IDS]:
        raise ValueError("Test geometries disagree with the frozen cohort")
    sources_by_method = {}
    for method in METHODS:
        arm = arms[method]
        checkpoint, evaluation, run = map(Path, (arm["checkpoint"], arm["evaluation"], arm["run"]))
        scored, runtime = read(evaluation), read(run / "runtime.json")
        if (scored["status"] != "passed" or scored["steps"] != 20000 or scored["count"] != 64 or
                sorted(keyed(scored["records"], "index")) != IDS or
                Path(scored["run"]) / scored["checkpoint"] != checkpoint or
                Path(scored["reference"]) != manifest.parent or scored["training_performed"] or
                checkpoint.name != "model_final.eqx" or runtime["training_uses_reference_targets"] or
                runtime["seed"] != arm["seed"] or runtime["checkpoint_selection"] != "fixed training budget"):
            raise ValueError(f"Wrong frozen checkpoint or evaluation for {method}")
        initial = Path(runtime["inputs"]) / "manifest.json"
        training = {geometry_key(g) for g in read(initial)["geometries"]}
        refresh = run / "online_refresh.jsonl"
        with refresh.open() as stream:
            for line in stream:
                training.update(geometry_key(r["geometry"]) for r in json.loads(line)["records"])
        training_receipt = read(run / "online_validation.json")
        dev = Path(runtime["reference"]) / "manifest.json"
        development = {geometry_key(row["geometry"]) for row in read(dev)["cases"]}
        if (training_receipt["status"] != "passed" or training_receipt["updates"] != 20000 or
                training_receipt["distinct_sampled_geometries"] != len(training) or
                test_geometries & (training | development)):
            raise ValueError(f"Training/development identities differ from the recorded independent split: {method}")
        expected_files = {f"prediction_{i:03d}.npz" for i in IDS}
        if {p.name for p in evaluation.parent.glob("prediction_*.npz")} != expected_files:
            raise ValueError(f"Saved prediction files differ from the 64 requested IDs for {method}")
        sources_by_method[method] = dict(label=arm["label"], seed=arm["seed"], checkpoint_step=20000,
            checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint), evaluation=str(evaluation),
            configuration=arm["configuration"], initial_inputs=str(initial), online_refresh=str(refresh),
            distinct_training_geometries=len(training), development_manifest=str(dev),
            development_geometries=len(development), test_overlap=0)
    cases = []
    for i in IDS:
        target = manifest.parent / reference_cases[i]["file"]
        if target != Path(ref_info["files"][i]) or not target.is_file():
            raise ValueError(f"Original independent reference path does not match for ID {i}")
        predictions = {m: str(Path(arms[m]["evaluation"]).parent / f"prediction_{i:03d}.npz") for m in METHODS}
        cases.append(dict(test_id=i, reference=str(target), predictions=predictions))
    index = dict(source=str(MANIFEST.resolve()), reference_manifest=str(manifest), frozen_cohort=reference["cohort"],
                 backend=reference["backend"], length_scale_um=reference["config"]["nondim"]["L_c"]*1e6,
                 physical_times_seconds=ref_info["physical_times_seconds"], channels=ref_info["channels"],
                 methods=sources_by_method, cases=cases)
    output.mkdir(parents=True, exist_ok=True)
    write(output / "field_index.json", index)
    return index


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_errors(index, output):
    pub = keyed(read(MANIFEST)["arms"], "key")
    case_meta = keyed(read(index["reference_manifest"])["cases"], "index")
    archived = {m: keyed(read(index["methods"][m]["evaluation"])["records"], "index") for m in METHODS}
    clock = np.asarray(index["physical_times_seconds"])
    np.testing.assert_allclose(clock, np.arange(11) * 35, rtol=0, atol=1e-12)
    rows, alignment = [], []
    differences = []
    for case in index["cases"]:
        i = case["test_id"]
        with np.load(case["reference"], allow_pickle=False) as f:
            xy, cells, weights = (f[k] for k in ("points", "triangles", "volumes"))
            t, physical, truth = (f[k] for k in ("times", "physical_time", "fields"))
        np.testing.assert_array_equal(physical, clock)
        np.testing.assert_allclose(t * 350, physical, rtol=0, atol=1e-12)
        n = case_meta[i]["mesh"]["nodes"]
        if (truth.shape != (11, n, 2) or xy.shape != (n, 2) or not np.isfinite(truth).all() or
                cells.shape != (case_meta[i]["mesh"]["triangles"], 3) or
                len(np.unique(xy, axis=0)) != n or len(case_meta[i]["geometry"]["particles"]) != 6):
            raise ValueError(f"FEM topology or channel/field dimensions disagree for {i}")
        np.testing.assert_array_equal(np.unique(cells), np.arange(n))
        np.testing.assert_allclose(xy.min(axis=0), (0, 0), atol=1e-13, rtol=0)
        np.testing.assert_allclose(xy.max(axis=0), (1, .6), atol=1e-13, rtol=0)
        edges = xy[cells[:, 1:]] - xy[cells[:, :1]]
        areas = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]) / 2
        if not np.all(areas > 0) or not np.all(weights > 0):
            raise ValueError(f"Degenerate cell or node mass in {i}")
        np.testing.assert_allclose(areas.sum(), case_meta[i]["mesh"]["area"], rtol=1e-12, atol=0)
        lumped = np.bincount(cells.ravel(), weights=np.repeat(areas/3, 3), minlength=n)
        np.testing.assert_allclose(lumped, weights, rtol=1e-11, atol=1e-18)
        truth = np.asarray(truth, dtype=np.float64)
        denominators = np.sum(truth**2, axis=(0, 1))
        match = dict(test_id=i, nodes=n, triangles=len(cells), times=len(t), area_nd=areas.sum(),
                     reference_sha256=digest(case["reference"]))
        for method in METHODS:
            path = Path(case["predictions"][method])
            with np.load(path, allow_pickle=False) as p:
                np.testing.assert_array_equal(p["points"], xy)
                np.testing.assert_array_equal(p["times"], t)
                prediction = np.asarray(p["prediction"], dtype=np.float64)
            if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid {method} field on test ID {i}")
            match[method + "_sha256"] = digest(path)
            numerators = np.sum((prediction-truth)**2, axis=(0, 1))
            actual = np.sqrt(numerators/denominators)
            score = archived[method][i]
            np.testing.assert_allclose(numerators, score["numerator"], rtol=3e-13, atol=1e-14)
            np.testing.assert_allclose(denominators, score["denominator"], rtol=3e-13, atol=1e-14)
            np.testing.assert_allclose(actual, [score["phi"], score["concentration"]], rtol=2e-13, atol=1e-15)
            expected = pub[method]["final_values"][i][:2]
            np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-15)
            differences.append(np.max(np.abs(actual-expected)))
            rows.append(dict(test_id=i, method=method, nodes=n, saved_times=len(t),
                             phi_relative_l2_pct=100*actual[0], concentration_relative_l2_pct=100*actual[1],
                             phi_error_sum_sq=numerators[0], phi_fem_sum_sq=denominators[0],
                             concentration_error_sum_sq=numerators[1], concentration_fem_sum_sq=denominators[1]))
        alignment.append(match)
    write_rows(output / "case_errors.csv", rows)
    write_rows(output / "field_alignment.csv", alignment)
    summary = dict(
        checkpoint_updates=20000, test_ids=IDS, shape="(11 times, native FEM nodes, phi and concentration)",
        common_clock_seconds=clock.tolist(), exact_shared_positions_and_times=len(rows),
        alignment="Identical point coordinates, node order and time arrays for every prediction and its independent FEM",
        node_count_range=[min(r["nodes"] for r in alignment), max(r["nodes"] for r in alignment)],
        metric="100 * sqrt(sum((prediction-FEM)^2) / sum(FEM^2)) separately per ID and channel over all 11 saved times and all nodes with equal weights",
        largest_absolute_discrepancy_from_published_relative_l2=float(max(differences)),
        methods={}, numpy_version=np.__version__)
    for method in METHODS:
        by_id = [r for r in rows if r["method"] == method]
        summary["methods"][method] = {}
        for ch in ("phi", "concentration"):
            values = np.array([r[ch + "_relative_l2_pct"] for r in by_id])
            np.testing.assert_allclose(values.mean(), 100 * pub[method]["final_statistics"][ch]["mean"],
                                       rtol=2e-13, atol=1e-14)
            summary["methods"][method][ch] = dict(mean_pct=values.mean(), median_pct=np.median(values),
                min_pct=values.min(), max_pct=values.max(), min_id=int(np.argmin(values)), max_id=int(np.argmax(values)))
    write(output / "field_summary.json", summary)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-only", action="store_true", help="Read source identities before loading field values")
    args = parser.parse_args()
    sources = make_index(args.output)
    if not args.index_only:
        paired_errors(sources, args.output)
