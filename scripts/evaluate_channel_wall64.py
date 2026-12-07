"""Evaluate a final 20k channel checkpoint on the same 64 FEM trajectories as the explicit-wall PINO."""
import argparse
import os
from pathlib import Path
import resource
import time

import jax
from ml_collections import ConfigDict
import numpy as np

from scripts.compare_channel_wall_training import (
    ROOT, baseline, compare, completed_rows, development_metadata, digest, read, write_csv, write_json,
)
from scripts.evaluate_channel_three_method64 import (
    COVERAGE, FIELDS, TIMES, load_references, make_predictor, require, scores, verify_split,
)


PUBLISHED = ROOT / "artifacts/channel_three_method64.json"


def sample_audit(baseline_run, run):
    paths = [p / "sampling.npz" for p in (baseline_run, run)]
    shapes = {"indices": (20000, 8), "draw_ids": (20000, 8), "amplitudes": (20000, 8, 16), "times": (20000, 36)}
    checks = {}
    with np.load(paths[0]) as before, np.load(paths[1]) as after:
        require(set(before.files) == set(after.files) == set(shapes), "Different training sampling protocol")
        for key, shape in shapes.items():
            a, b = before[key], after[key]
            require(a.shape == b.shape == shape and a.dtype == b.dtype, f"Different {key} shape or dtype")
            check = dict(shape=list(shape), dtype=a.dtype.name, entries=a.size,
                         changed_values=int(np.count_nonzero(a != b)))
            if key == "times":
                require(a.dtype == np.float32 and np.isfinite(a).all() and np.isfinite(b).all()
                        and a.min() >= 0 and b.min() >= 0, "Expected finite nonnegative FP32 times")
                seconds = np.abs(a.astype(np.float64) - b)
                # Positive float32 bit patterns are monotone. Allow rounding of (stratum+u)*T/N.
                ulps = np.abs(a.view(np.uint32).astype(np.int64) - b.view(np.uint32).astype(np.int64))
                check.update(max_abs_seconds=float(seconds.max()), mean_abs_seconds=float(seconds.mean()),
                             max_ulp=int(ulps.max()), allowed_ulp=4,
                             updates_with_changed_times=int(np.any(a != b, axis=1).sum()))
                require(check["max_ulp"] <= check["allowed_ulp"], f"Different physical time samples: {check}")
            else:
                require(check["changed_values"] == 0, f"Different actual training {key}: {check}")
            checks[key] = check
    return dict(baseline=str(paths[0]), candidate=str(paths[1]), baseline_sha256=digest(paths[0]),
                candidate_sha256=digest(paths[1]), arrays=checks)


def initial_state_audit(baseline_path, candidate_path):
    hashes = [digest(path) for path in (baseline_path, candidate_path)]
    leaves = elements = changed = changed_leaves = 0
    max_abs, delta2, base2 = 0.0, 0.0, 0.0
    # Equinox default serialisation is a stream of unpickled .npy array leaves in pytree order.
    with baseline_path.open("rb") as old, candidate_path.open("rb") as new:
        while old.tell() < baseline_path.stat().st_size:
            require(new.tell() < candidate_path.stat().st_size, "Missing cold-state array leaves")
            a, b = (np.load(stream, allow_pickle=False) for stream in (old, new))
            require(a.shape == b.shape and a.dtype == b.dtype, f"Incompatible {baseline_path.name} leaf {leaves}")
            require(np.isfinite(a).all() and np.isfinite(b).all(), f"Nonfinite initial state in leaf {leaves}")
            count = int(np.count_nonzero(a != b))
            if np.issubdtype(a.dtype, np.integer):
                require(count == 0, f"Integer optimizer state differs in leaf {leaves}")
            else:
                require(np.issubdtype(a.dtype, np.floating), f"Unexpected cold-state dtype {a.dtype}")
            base = a.astype(np.float64)
            delta = b.astype(np.float64) - base
            max_abs = max(max_abs, float(np.max(np.abs(delta), initial=0)))
            base2 += float(np.sum(base*base))
            delta2 += float(np.sum(delta*delta))
            changed += count
            changed_leaves += int(count > 0)
            elements += a.size
            leaves += 1
        require(new.tell() == candidate_path.stat().st_size, "Extra cold-state array leaves")
    return dict(baseline=str(baseline_path), candidate=str(candidate_path), baseline_sha256=hashes[0],
                candidate_sha256=hashes[1], byte_identical=hashes[0] == hashes[1], leaves=leaves, elements=elements,
                changed_values=changed, changed_leaves=changed_leaves, max_abs_difference=max_abs,
                absolute_l2=float(np.sqrt(delta2)), baseline_l2=float(np.sqrt(base2)),
                relative_l2=float(np.sqrt(delta2/base2)) if base2 > 0 else None)


def matching_streams(baseline_run, run):
    for name in ("known_inputs.npz", "evaluation_inputs.npz", "reserved_geometries.npz"):
        with np.load(baseline_run / name) as old, np.load(run / name) as current:
            np.testing.assert_array_equal(current["amplitudes"], old["amplitudes"])
    old, new = (completed_rows(path / "online_inputs.jsonl") for path in (baseline_run, run))
    require(len(old) == len(new) == 798, "Incomplete rolling geometry records")
    for a, b in zip(old, new, strict=True):
        require(a["draw_id"] == b["draw_id"], "Rolling geometry draw order changed")
        np.testing.assert_array_equal(a["training_amplitudes"], b["training_amplitudes"])
    return dict(rolling_draws=len(new), sampling=sample_audit(baseline_run, run),
                initial_state={name: initial_state_audit(baseline_run/name, run/name)
                               for name in ("model_initial.eqx", "optimizer_initial.eqx")})


def oracle():
    published = read(PUBLISHED)
    for relative_path, checksum in published["provenance"].items():
        require(digest(ROOT / relative_path) == checksum, f"Published evaluation input changed: {relative_path}")
    ranked = read(COVERAGE / "channel-ranked64.json")
    plan = read(COVERAGE / "channel-test64.json")
    audit = read(COVERAGE / "channel-heldout64-validation.json")
    ids, amplitudes, points, _, references = load_references(ranked, plan, audit)
    old = next(arm for arm in published["arms"] if arm["method"] == "nonlocal")
    require(digest(old["prediction_archive"]) == old["prediction_sha256"], "Old prediction archive changed")
    with np.load(old["prediction_archive"]) as archive:
        for key, value in (("ids", ids), ("times", TIMES), ("amplitudes", amplitudes), ("points", points)):
            np.testing.assert_array_equal(archive[key], value)
        raw = archive["fields"]
    require(len(old["cases"]) == len(raw) == len(references) == 64, "Expected the full paired cohort")
    for i, (case, pred, target) in enumerate(zip(old["cases"], raw, references, strict=True)):
        require(case["draw_id"] == ids[i] and case["sample_number"] == i + 1, "Changed geometry order")
        for field, norm in scores(pred, target).items():
            np.testing.assert_allclose(norm["error"], case["errors"][field], rtol=1e-12, atol=0)
    return old, plan, ids, amplitudes, points, references


def evaluate(run, output):
    start = time.perf_counter()
    jax.config.update("jax_enable_x64", False)
    require(jax.default_backend() == "cpu", "Run the qualified replay with JAX_PLATFORMS=cpu")
    prior_run, prior_monitor = baseline()
    summary = read(run / "summary.json")
    require(summary["status"] == "completed" and summary["iterations"] == 20000, "Only evaluate the final 20k run")
    current_monitor = completed_rows(run / "metrics.jsonl")
    compare(current_monitor, prior_monitor)
    require(len(current_monitor) == len(prior_monitor), "Missing development measurements")
    development = development_metadata(run, prior_run, Path(prior_monitor[0]["reference"]))
    old, plan, ids, amps, points, targets = oracle()
    require(Path(old["configuration"]).parent == prior_run, "Different published baseline run")
    verify_split(run, plan, amps)
    pairing = matching_streams(prior_run, run)
    output.mkdir(parents=True, exist_ok=True)
    config = ConfigDict(read(run / "config.json"))
    checkpoint = run / "model_final.eqx"
    predict = make_predictor(dict(run=str(run), checkpoint=str(checkpoint)), config)
    cases, rows, raw = [], [], []
    for i, draw in enumerate(ids):
        prediction = predict(amps[i], points[i])
        norms = scores(prediction, targets[i])
        cases.append(dict(draw_id=int(draw), sample_number=i + 1, norms=norms))
        for field, norm in norms.items():
            before = 100 * old["cases"][i]["errors"][field]
            after = 100 * norm["error"]
            rows.append(dict(sample_number=i+1, draw_id=int(draw), field=field,
                             baseline_pct=before, candidate_pct=after, change_pp=after-before))
        raw.append(prediction)
        if (i+1) % 8 == 0:
            print(f"Independent FEM evaluation: {i+1}/64", flush=True)
    archive = output / "predictions.npz"
    partial = archive.with_suffix(".partial.npz")
    np.savez_compressed(partial, ids=ids, sample_numbers=np.arange(1, 65), times=TIMES, amplitudes=amps,
                        points=points, fields=np.stack(raw))
    partial.replace(archive)
    table = output / "paired-heldout64.csv"
    write_csv(table, rows)
    statistics = {}
    for field in FIELDS:
        paired = [r for r in rows if r["field"] == field]
        before = np.array([r["baseline_pct"] for r in paired])
        after = np.array([r["candidate_pct"] for r in paired])
        np.testing.assert_allclose(before.mean(), old["mean"][field]*100, atol=0, rtol=1e-12)
        statistics[field] = dict(baseline_mean_pct=float(before.mean()), candidate_mean_pct=float(after.mean()),
                                 mean_change_pp=float((after-before).mean()),
                                 baseline_median_pct=float(np.median(before)), candidate_median_pct=float(np.median(after)),
                                 improved_geometries=int((after < before).sum()), paired_geometries=len(paired))
    report = dict(status="completed", run=str(run), final_step=20000, seed=config.train.seed,
                  checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                  config=str(run/"config.json"), config_sha256=digest(run/"config.json"),
                  evaluation="Fixed final step. Identical 64 test geometries, 3840 points and 13 times per geometry. "
                             "Space-time relative L2 per geometry, then arithmetic mean; joint velocity, pressure "
                             "and chemical potential exclude t=0. Separate FEM space/time gates on phase, velocity, pressure.",
                  times=TIMES.tolist(), gids=ids.tolist(), training_draws_matched=pairing["rolling_draws"],
                  training_pairing=pairing, heldout_overlap=0,
                  published_baseline=str(PUBLISHED), baseline_report_sha256=digest(PUBLISHED),
                  baseline_raw=str(old["prediction_archive"]), baseline_raw_sha256=old["prediction_sha256"],
                  prediction_archive=str(archive), prediction_sha256=digest(archive),
                  paired_csv=str(table), paired_csv_sha256=digest(table), development=development, statistics=statistics,
                  cases=cases, norm_units="fractions", elapsed_seconds=time.perf_counter()-start,
                  backend=jax.default_backend(), jax_version=jax.__version__, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  prediction_dtype="float32", norm_dtype="float64")
    write_json(output / "heldout64.json", report)
    for field, stats in statistics.items():
        print(f"{field}: baseline {stats['baseline_mean_pct']:.4f}%, candidate {stats['candidate_mean_pct']:.4f}%, "
              f"change {stats['mean_change_pp']:+.4f} pp", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.run.resolve(), args.output.resolve())
