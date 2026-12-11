"""Evaluate the saved Melting ablation checkpoints on the matched FD bank."""

import argparse
import json
import os
import shlex
from pathlib import Path

import numpy as np

from docs.tasks.melting_pino_fd_evaluation import read, score, summarize


def load_references(pino_receipt):
    cases = {}
    for row in pino_receipt["per_case"]:
        index = row["case"]
        with (np.load(row["reference_direct"], allow_pickle=False) as direct,
              np.load(row["reference_fd"], allow_pickle=False) as fd):
            for key in ("parameters", "points", "time"):
                np.testing.assert_array_equal(direct[key], fd[key])
            cases[index] = {key: direct[key] for key in ("parameters", "points", "time")}
            cases[index].update(direct=direct["phi"], fd=fd["phi"])
    if sorted(cases) != list(range(2, 66)):
        raise ValueError("The paired reference bank must contain exactly the published held-out IDs")
    return cases


def load_prediction(path, reference):
    with np.load(path, allow_pickle=False) as data:
        for key in ("parameters", "points", "time"):
            np.testing.assert_array_equal(reference[key], data[key])
        if "target" in data.files:
            np.testing.assert_array_equal(reference["direct"], data["target"])
        return data["prediction"]


class Inference:
    """Lazily initialize the fixed-chunk GPU evaluator for uncached fields."""

    def __init__(self):
        self.predictors = {}

    def load(self, config, checkpoint):
        import equinox as eqx
        import jax
        from ml_collections import ConfigDict

        from examples.icemelting3d.operator_data import build_network
        from examples.icemelting3d.operator_training import make_predictor

        c = ConfigDict(config)
        jax.config.update("jax_enable_x64", False)
        jax.config.update("jax_default_matmul_precision", c.train.matmul_precision)
        if jax.default_backend() != "gpu":
            raise ValueError("Uncached Melting predictions require GPU fixed-chunk inference")
        if c.operator.evaluation_chunk != 1024 or c.train.matmul_precision != "highest":
            raise ValueError("Checkpoint does not match the verified inference settings")
        key = (tuple(c.arch.image_shape), c.physical.eps_star, c.initial.sdf_iterations,
               json.dumps(config["phase"], sort_keys=True),
               json.dumps(config["operator"].get("initial_condition"), sort_keys=True))
        if key not in self.predictors:
            self.predictors[key] = make_predictor(c)
        model = eqx.tree_deserialise_leaves(checkpoint, build_network(c, jax.random.key(0)))
        return self.predictors[key], model


def evaluate(entry, run_root, cases, main_receipt, inference, output):
    run = run_root / entry["run"]
    checkpoint = run / entry["weight"]
    configuration = run / "config.json"
    config = read(configuration)
    if (not checkpoint.is_file() or config["train"]["seed"] != entry["seed"]
            or config["train"]["iterations"] < entry["step"]):
        raise ValueError(f"Checkpoint identity mismatch for {entry}")
    original_manifest = read(Path(config["operator"]["dataset_path"]) / "manifest.json")
    original_ids = original_manifest["test_indices"]
    for index in original_ids:
        np.testing.assert_array_equal(original_manifest["parameters"][index], cases[index]["parameters"])
    direct_manifest = read(Path(main_receipt["reference_direct_bank"]) / "manifest.json")
    for key in ("physical", "nondim", "grid", "initial", "snapshots", "evaluation_axis_points"):
        if original_manifest["identity"][key] != direct_manifest["identity"][key]:
            raise ValueError(f"Reference identity mismatch for {entry['run']}: {key}")

    archived_scores = {}
    registered = {}
    if entry["published_terminal"]:
        summary = read(run / "summary.json")
        if summary["test"]["step"] != entry["step"]:
            raise ValueError(f"Final score and checkpoint steps disagree in {run}")
        archived_scores = {row["index"]: row for row in summary["test"]["conditions"]}
        if sorted(archived_scores) != original_ids:
            raise ValueError(f"Incomplete original test receipt in {run}")
        if str(checkpoint) == main_receipt["checkpoint"]:
            registered = {r["case"]: Path(r["archived_prediction"]) for r in main_receipt["per_case"]}
        registered.update({i: run / f"prediction_{i:03d}.npz" for i in archived_scores})

    missing = sorted(set(cases) - set(registered))
    fresh = []
    replay_max = None
    if missing:
        if entry["group"] == "spatial_operator_legacy":
            expected = shlex.split(read(run / "execution.json")["xla_flags"])
            actual = shlex.split(os.environ.get("XLA_FLAGS", ""))
            if not all(flag in actual for flag in expected):
                raise ValueError(f"{entry['group']} requires the archived XLA flags: {expected}")
        predictor, model = inference.load(config, checkpoint)
        if registered:
            gaps = []
            for index, path in registered.items():
                inputs = cases[index]
                archived = load_prediction(path, inputs)
                replay = predictor(model, inputs["parameters"], inputs["points"], inputs["time"])
                gaps.append(float(np.max(np.abs(archived - replay))))
            replay_max = max(gaps)
            if not np.isfinite(gaps).all() or replay_max > 2e-5:
                raise ValueError(f"Archived phase replay failed for {entry['run']}: {replay_max}")
    rows = []
    for index, inputs in cases.items():
        if index in registered:
            value = load_prediction(registered[index], inputs)
        else:
            value = predictor(model, inputs["parameters"], inputs["points"], inputs["time"])
            fresh.append(value)
        direct = score(value, inputs["direct"])
        if index in archived_scores:
            for metric in ("pooled", "terminal"):
                np.testing.assert_allclose(direct[f"{metric}_percent"] / 100,
                                           archived_scores[index][f"{metric}_phi"],
                                           rtol=1e-8, atol=1e-11)
        rows.append({"case": index, "volume": {"direct": direct, "fd": score(value, inputs["fd"])}})

    fresh_file = None
    if fresh:
        fresh_file = output / f"{entry['run']}-{entry['step']:05d}.npz"
        np.savez(fresh_file, case_ids=np.asarray(missing), predictions=np.stack(fresh))
    original = [r for r in rows if r["case"] in original_ids]
    return {
        **entry, "checkpoint": str(checkpoint), "configuration": str(configuration),
        "original_test_ids": original_ids,
        "cached_prediction_paths": {str(k): str(p) for k, p in sorted(registered.items())},
        "fresh_predictions": None if fresh_file is None else str(fresh_file),
        "archived_volume_replay_max_abs": replay_max,
        "fresh_xla_flags": None if not fresh else os.environ.get("XLA_FLAGS", ""),
        "cohort64": summarize(rows, "volume"),
        "original_cohort": summarize(original, "volume"),
        "per_case": rows,
    }


def main(args):
    receipt = read(args.main_evaluation)
    cases = load_references(receipt)
    entries = [row for row in read(args.catalog)
               if (args.group is None or row["group"] == args.group)
               and row["group"] != args.exclude_group]
    if not entries:
        raise ValueError("No checkpoint matches the selected group")
    args.fields.mkdir(parents=True, exist_ok=True)
    inference = Inference()
    models = []
    for entry in entries:
        model = evaluate(entry, args.runs, cases, receipt, inference, args.fields)
        models.append(model)
        group = model["cohort64"]
        direct = group["direct"]["pooled"]["mean_percent"]
        fd = group["fd"]["pooled"]["mean_percent"]
        print(f"{entry['group']} {entry['label']} {entry['step']}  {direct:.6f}% -> {fd:.6f}%", flush=True)
        key = f"{entry['run']}-{entry['step']:05d}"
        (args.fields / f"{key}.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
    result = {
        "metric": receipt["metric"], "support": receipt["supports"]["volume"],
        "reference_direct_bank": receipt["reference_direct_bank"], "fd_nodes_per_axis": receipt["fd_nodes_per_axis"],
        "fd_dt_star": receipt["fd_dt_star"], "times_seconds": receipt["times_seconds"],
        "checkpoint_count": len(models), "cohort_case_count": len(cases), "models": models,
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-evaluation", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    group_filter = parser.add_mutually_exclusive_group()
    group_filter.add_argument("--group")
    group_filter.add_argument("--exclude-group")
    main(parser.parse_args())
