"""Replay three frozen channel PINOs and score the 64 independently qualified FEM trajectories."""
import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np

from examples.channel_nsch2d.network import build_network, encode, fields
from scripts.pino_comparison_data import METHODS, norm
from scripts.render_channel_prediction_extension import encoder_data
from scripts.render_channel_ranked24 import TIMES, digest, read


ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "assets/pino-case-coverage"
FIELDS = {"phi": (0, 0, 1), "velocity": (1, 2, 4), "pressure": (1, 4, 5), "chemical": (1, 1, 2)}
REPLAY_TOLERANCE = 2e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_split(folder, plan, amplitudes):
    def fingerprints(values):
        values = np.asarray(values, dtype="<f4").reshape(-1, 16)
        return {row.tobytes() for row in values}

    protected = set()
    for name in ("known_inputs.npz", "evaluation_inputs.npz", "reserved_geometries.npz"):
        with np.load(folder / name) as bank:
            protected.update(fingerprints(bank["amplitudes"]))
    rolling = [json.loads(line)["training_amplitudes"]
               for line in (folder / "online_inputs.jsonl").read_text().splitlines()]
    protected.update(fingerprints(rolling))
    test = fingerprints(amplitudes)
    require(len(rolling) == plan["rolling_training_draws_checked"] == 798 and
            len(protected) == plan["protected_distinct_in_training_precision"] == 818,
            f"Incomplete or changed training/monitor/reserved geometry banks in {folder}")
    require(len(test) == 64 and test.isdisjoint(protected), f"Geometry overlap in {folder}")


def scores(values, reference):
    require(values.shape == reference.shape == (13, 3840, 5), "Unexpected channel output shape")
    return {field: norm(values[start:, :, lo:hi], reference[start:, :, lo:hi])
            for field, (start, lo, hi) in FIELDS.items()}


def make_predictor(arm, config):
    require(config.train.iterations == 20000 and config.train.seed == 42
            and config.train.compute_dtype == "float32" and "boundary_sampling" not in config,
            "Expected the original frozen seed-42 20k channel model and encoder")
    with np.load(Path(arm["run"]) / "known_inputs.npz") as bank:
        for name, value in encoder_data(bank["amplitudes"][0], config).items():
            np.testing.assert_array_equal(value, bank[name][0])
    jax.config.update("jax_default_matmul_precision", config.train.matmul_precision)
    key, _ = jax.random.split(jax.random.PRNGKey(config.train.seed))
    net = eqx.tree_deserialise_leaves(arm["checkpoint"], build_network(config, key))
    evaluate = eqx.filter_jit(lambda model, data, xy, times:
                              fields(model, encode(model, data), xy, times, data["amplitudes"], config))
    times = jnp.asarray(TIMES, dtype=jnp.float32)

    def predict(amplitudes, xy):
        data = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float32), encoder_data(amplitudes, config))
        result = np.asarray(evaluate(net, data, jnp.asarray(xy, dtype=jnp.float32), times))
        require(result.dtype == np.float32 and np.isfinite(result).all(), "Invalid network output")
        return result

    return predict


def historical_replay(arm, predict):
    folder = Path(arm["run"]) / "unseen3"
    rows = read(folder / "evaluation.json")["per_geometry"]
    np.testing.assert_array_equal([r["index"] for r in rows], np.arange(3))
    checks = []
    for row, published in zip(rows, arm["final_errors"], strict=True):
        path = folder / f"case_{row['index']:03d}/prediction.npz"
        with np.load(path) as old, np.load(row["reference"]) as fine:
            for name in ("amplitudes", "points", "time"):
                np.testing.assert_array_equal(fine[name], old[name])
            np.testing.assert_array_equal(old["time"], TIMES)
            reference, saved = fine["fields"], old["fields"]
            np.testing.assert_array_equal(reference, old["reference"])
            result = predict(old["amplitudes"], old["points"])
        gaps = {k: v["error"] for k, v in scores(result, saved).items()}
        require(max(gaps.values()) <= REPLAY_TOLERANCE,
                f"Frozen CPU replay failed for {arm['method']} ID {row['index']}: {gaps}")
        actual = {k: v["error"] for k, v in scores(result, reference).items()}
        original = {k: v["error"] for k, v in scores(saved, reference).items()}
        np.testing.assert_allclose(list(original.values()), published, atol=1e-12, rtol=0)
        np.testing.assert_allclose(list(original.values()), [row["metrics"][k] for k in FIELDS],
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(list(actual.values()), published, atol=REPLAY_TOLERANCE, rtol=0)
        checks.append(dict(draw_id=row["index"], archived_prediction=str(path), reference=row["reference"],
                           archived_errors=original, replayed_errors=actual, relative_field_difference=gaps))
    return checks


def load_references(ranked, plan, audit):
    require(audit["status"] == "passed" and audit["verified_refinement_triples"] == 64
            and audit["verified_fem_trajectories"] == 192 and ranked["cohort_count"] == 64,
            "Missing qualified 64-geometry cohort")
    require(digest(ranked["prediction_archive"]) == ranked["prediction_sha256"] == audit["prediction_sha256"]
            and digest(COVERAGE / "channel-test64.json") == ranked["plan_sha256"] == audit["frozen_plan_sha256"],
            "Changed source plan or archived nonlocal phase")
    with np.load(ranked["prediction_archive"]) as archive:
        ids, amplitudes, points, phase = (archive[k] for k in ("ids", "amplitudes", "points", "phase"))
        np.testing.assert_array_equal(archive["times"], TIMES)
    np.testing.assert_array_equal(ids, [g["draw_id"] for g in plan["new_geometries"]])
    np.testing.assert_array_equal(amplitudes, [g["coefficients"] for g in plan["new_geometries"]])
    require(phase.shape == (64, 13, 3840) and points.shape == (64, 3840, 2), "Invalid archived queries")
    references = []
    for i, source in enumerate(ranked["sources"]):
        require(source["draw_id"] == ids[i] and source["sample_number"] == i + 1,
                "Reference manifest order differs from predictions")
        require(digest(source["source"]) == source["source_sha256"] and
                digest(source["gate"]) == source["gate_sha256"], "Changed FEM reference or gate")
        gate = read(source["gate"])
        require(gate["reference"] == source["source"] and gate["status"] == gate["common_queries"]["status"]
                == "passed", "Unqualified fine FEM reference")
        with np.load(source["source"]) as fine:
            np.testing.assert_array_equal(fine["time"], TIMES)
            np.testing.assert_array_equal(fine["amplitudes"], amplitudes[i])
            np.testing.assert_array_equal(fine["points"], points[i])
            references.append(fine["fields"])
    require(len(references) == 64, "Expected all 64 independent fine references")
    return ids, amplitudes, points, phase, references


def main(raw_dir, output):
    history_path = ROOT / "artifacts/pino_three_method_figures.json"
    history = next(r for r in read(history_path)["cases"] if r["example"] == "channel_nsch2d")
    require(tuple(a["method"] for a in history["arms"]) == METHODS, "Unexpected method order")
    ranked_path, plan_path = COVERAGE / "channel-ranked64.json", COVERAGE / "channel-test64.json"
    audit_path = COVERAGE / "channel-heldout64-validation.json"
    ranked, plan, audit = map(read, (ranked_path, plan_path, audit_path))
    ids, amps, xy, archived_phase, references = load_references(ranked, plan, audit)
    jax.config.update("jax_enable_x64", False)
    require(jax.default_backend() == "cpu", "Run with JAX_PLATFORMS=cpu for the qualified FP32 replay")
    raw_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for arm in history["arms"]:
        method = arm["method"]
        config = ConfigDict(read(arm["configuration"]))
        # Check every method's own training refreshes, monitoring and reserved banks.
        verify_split(Path(arm["run"]), plan, amps)
        if method == "nonlocal":
            require(arm["checkpoint"] == ranked["checkpoint"] and digest(arm["checkpoint"]) ==
                    ranked["checkpoint_sha256"] == audit["checkpoint_sha256"], "Changed nonlocal checkpoint")
        predict = make_predictor(arm, config)
        replay = historical_replay(arm, predict)
        print(f"{method}: passed historical three-case field replay", flush=True)
        cases, raw, phase_gaps = [], [], []
        for i, draw in enumerate(ids):
            result = predict(amps[i], xy[i])
            norms = scores(result, references[i])
            cases.append(dict(sample_number=i + 1, draw_id=int(draw),
                              errors={k: v["error"] for k, v in norms.items()}, norms=norms))
            raw.append(result)
            if method == "nonlocal":
                gap = norm(result[..., 0], archived_phase[i])["error"]
                require(gap <= REPLAY_TOLERANCE, f"Disagreement with published phase at draw {draw}: {gap}")
                phase_gaps.append(gap)
            if (i + 1) % 16 == 0:
                print(f"{method}: {i + 1}/64", flush=True)
        path = raw_dir.resolve() / f"{method}.npz"
        partial = path.with_suffix(".partial.npz")
        np.savez_compressed(partial, ids=ids, sample_numbers=np.arange(1, 65), times=TIMES, points=xy,
                            amplitudes=amps, fields=np.stack(raw))
        partial.replace(path)
        samples = {k: [r["errors"][k] for r in cases] for k in FIELDS}
        summary = dict(method=method, checkpoint=arm["checkpoint"], checkpoint_sha256=digest(arm["checkpoint"]),
                       configuration=arm["configuration"], configuration_sha256=digest(arm["configuration"]),
                       prediction_archive=str(path), prediction_sha256=digest(path), cases=cases,
                       mean={k: float(np.mean(v)) for k, v in samples.items()},
                       median={k: float(np.median(v)) for k, v in samples.items()},
                       training_refreshes_checked=plan["rolling_training_draws_checked"],
                       distinct_protected_geometries=plan["protected_distinct_in_training_precision"],
                       test_overlaps=0, historical_replay=replay)
        if phase_gaps:
            summary["maximum_relative_gap_to_published_phase64"] = max(phase_gaps)
        print(f"{method} means: {summary['mean']}", flush=True)
        results.append(summary)
    report = dict(status="passed", sample_count=64, seed=history["seed"], step=history["budget"],
                  fields=list(FIELDS), times=TIMES.tolist(), query_count=3840, model_outputs=["phi", "mu", "u", "v", "p"],
                  metric="Equal-point space-time relative L2 per geometry; aggregate is an arithmetic mean of 64 ratios. "
                         "Phase uses 13 times. Joint vector velocity, pressure and chemical potential use 12 positive times.",
                  units="fraction", reference_qualification="Existing BDF2 FEM space/time gates cover phase, velocity and pressure.",
                  historical_field_replay_tolerance=REPLAY_TOLERANCE, jax_version=jax.__version__, backend=jax.default_backend(),
                  provenance={str(p.relative_to(ROOT)): digest(p) for p in (history_path, ranked_path, plan_path, audit_path)},
                  references=[{k: s[k] for k in ("draw_id", "sample_number", "source", "source_sha256", "gate", "gate_sha256")}
                              for s in ranked["sources"]], arms=results)
    partial = output.with_suffix(".partial.json")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.raw_dir, args.output)
