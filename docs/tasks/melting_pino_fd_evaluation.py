"""Score the frozen Melting PINO on paired direct and local FD fields."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def score(prediction, reference):
    if prediction.shape != reference.shape or prediction.ndim != 2:
        raise ValueError("Prediction and reference must have matching (time, point) shapes")
    residual = np.subtract(prediction, reference, dtype=np.float64)
    squared = np.sum(residual**2, axis=1)
    norm = np.sum(np.square(reference, dtype=np.float64), axis=1)
    if np.any(norm <= 0) or not np.isfinite(squared + norm).all():
        raise ValueError("Undefined phase relative L2")
    return {
        "by_time_percent": (100 * np.sqrt(squared / norm)).tolist(),
        "pooled_percent": float(100 * np.sqrt(squared.sum() / norm.sum())),
        "terminal_percent": float(100 * np.sqrt(squared[-1] / norm[-1])),
    }


def summarize(rows, support):
    result = {}
    for reference in ("direct", "fd"):
        pairs = [row[support][reference] for row in rows]
        result[reference] = {
            "mean_by_time_percent": np.mean([pair["by_time_percent"] for pair in pairs], axis=0).tolist(),
        }
        for metric in ("pooled", "terminal"):
            values = np.array([pair[f"{metric}_percent"] for pair in pairs])
            result[reference][metric] = {
                "mean_percent": float(values.mean()),
                "median_percent": float(np.median(values)),
                "min_percent": float(values.min()),
                "max_percent": float(values.max()),
                "p95_percent": float(np.percentile(values, 95)),
                "max_case": rows[values.argmax()]["case"],
            }
    result["fd_minus_direct"] = {}
    for metric in ("pooled", "terminal"):
        key = f"{metric}_percent"
        delta = np.array([row[support]["fd"][key] - row[support]["direct"][key] for row in rows])
        result["fd_minus_direct"][metric] = {
            "mean_percentage_points": float(delta.mean()),
            "median_percentage_points": float(np.median(delta)),
            "min_percentage_points": float(delta.min()),
            "max_percentage_points": float(delta.max()),
            "max_increase_case": rows[delta.argmax()]["case"],
            "max_decrease_case": rows[delta.argmin()]["case"],
            "higher_count": int(np.count_nonzero(delta > 0)),
            "lower_count": int(np.count_nonzero(delta < 0)),
        }
    return result


def main(args):
    import equinox as eqx
    import jax
    from ml_collections import ConfigDict

    from examples.icemelting3d.operator_data import build_network, identity
    from examples.icemelting3d.operator_training import make_predictor
    from nonlocal_pinn.training.runtime import configure_gpu_policy

    selection = read(args.overview)["icemelting3d"]
    source = read(selection["source_report"])
    spec = read(args.selection)
    config = ConfigDict(read(source["config"]))
    if (source["checkpoint"] != selection["checkpoint"] or source["checkpoint"] != spec["checkpoint"]
            or source["config"] != spec["config"] or config.train.iterations != spec["checkpoint_step"]
            or config.train.seed != spec["runtime_seed"]):
        raise ValueError("Mismatch against the selected published PINO checkpoint")
    direct_bank = Path(source["records"][0]["reference"]).parent
    manifest = read(direct_bank / "manifest.json")
    physical_identity = identity(config)
    physical_identity["test_conditions"] = source["count"]
    if physical_identity != manifest["identity"]:
        raise ValueError("PINO configuration and direct bank identities do not match")
    records = sorted(source["records"], key=lambda row: row["index"])
    ids = [row["index"] for row in records]
    published = {row["sample_id"]: row for row in selection["rows"]}
    if ids != manifest["test_indices"] or ids != sorted(published) or len(ids) != 64:
        raise ValueError("Expected all 64 published held-out cases once each")

    fd_files = {}
    for directory in args.fd_dirs:
        summary = read(directory / "summary.json")
        if (Path(summary["bank"]) != direct_bank or summary["nodes_per_axis"] != 128
                or summary["primary_dt"] != 0.0125
                or summary["physics"] != physical_identity["physical"]
                or summary["nondimensionalization"] != physical_identity["nondim"]):
            raise ValueError(f"Unexpected FD bank identity at {directory}")
        for row in summary["cases"]:
            index = row["case"]
            if index in fd_files:
                raise ValueError(f"Repeated FD case {index}")
            fd_files[index] = directory / f"condition_{index:03d}.npz"
    if sorted(fd_files) != ids:
        raise ValueError("FD bank must contain all 64 matching held-out cases")

    configure_gpu_policy(config.train.gpu_policy)
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", config.train.matmul_precision)
    if jax.default_backend() != "gpu":
        raise ValueError("Use the declared GPU predictor for archived volume replay and slice queries")
    net = eqx.tree_deserialise_leaves(source["checkpoint"], build_network(config, jax.random.key(0)))
    predict = make_predictor(config)
    times = np.asarray(spec["times"])
    args.fields.mkdir(parents=True, exist_ok=False)
    rows = []
    for record in records:
        index = record["index"]
        direct_path = direct_bank / f"condition_{index:03d}.npz"
        if Path(record["reference"]) != direct_path:
            raise ValueError(f"Inconsistent direct path for case {index}")
        with (np.load(record["prediction"], allow_pickle=False) as saved,
              np.load(direct_path, allow_pickle=False) as direct,
              np.load(fd_files[index], allow_pickle=False) as fd):
            for key in ("parameters", "points", "time"):
                np.testing.assert_array_equal(direct[key], saved[key], err_msg=f"Case {index}: {key}")
                np.testing.assert_array_equal(direct[key], fd[key], err_msg=f"Case {index}: {key}")
            np.testing.assert_array_equal(direct["slice_points"], fd["slice_points"])
            np.testing.assert_array_equal(direct["time"], times)
            parameters = direct["parameters"]
            np.testing.assert_array_equal(parameters, manifest["parameters"][index])
            volume = saved["prediction"]
            replay = predict(net, parameters, direct["points"], times)
            replay_max = float(np.max(np.abs(volume - replay)))
            if not np.isfinite(replay_max) or replay_max > spec["replay_tolerance"]:
                raise ValueError(f"Archived prediction replay failed for case {index}: {replay_max}")
            sliced = predict(net, parameters, direct["slice_points"], times)
            if not np.isfinite(sliced).all() or sliced.min() < -1 or sliced.max() > 1:
                raise ValueError(f"Invalid physical slice phase for case {index}")
            volume_direct = score(volume, direct["phi"])
            for metric in ("pooled", "terminal"):
                np.testing.assert_allclose(volume_direct[f"{metric}_percent"] / 100,
                                           published[index][metric], rtol=1e-9, atol=1e-12)
            fields = args.fields / f"prediction_{index:03d}.npz"
            np.savez_compressed(fields, prediction=volume, replay=replay, slice_prediction=sliced,
                                parameters=parameters, points=direct["points"],
                                slice_points=direct["slice_points"], time=times)
            rows.append({
                "case": index, "reference_fd": str(fd_files[index]), "prediction_fields": str(fields),
                "archived_prediction": record["prediction"], "reference_direct": str(direct_path),
                "replay_max_abs_phase_difference": replay_max,
                "volume": {"direct": volume_direct, "fd": score(volume, fd["phi"])},
                "slice": {"direct": score(sliced, direct["slice_phi"]), "fd": score(sliced, fd["slice_phi"])},
            })
        if len(rows) % 8 == 0:
            print(f"Verified and scored {len(rows)}/{len(ids)} cases", flush=True)

    result = {
        "checkpoint": source["checkpoint"], "config": source["config"],
        "checkpoint_step": config.train.iterations, "runtime_seed": config.train.seed,
        "published_report": selection["source_report"], "cohort_case_count": len(ids),
        "reference_direct_bank": str(direct_bank), "fd_nodes_per_axis": 128, "fd_dt_star": 0.0125,
        "times_seconds": (times * config.nondim.T_c).tolist(),
        "metric": ("Equal-point phase relative L2 in percent. Pooled scores sum squares over all five "
                   "frames before division. Terminal scores use t=5 s. Each geometry has equal weight."),
        "supports": {"volume": "24^3 native diagnostic nodes", "slice": "128^2 native central XY plane"},
        "prediction_provenance": ("Volume scores use archived FP32 predictions verified against a fresh "
                                  "checkpoint replay. Both slice scores use the same new FP32 inference."),
        "backend": jax.default_backend(), "device": jax.devices()[0].device_kind,
        "jax_version": jax.__version__, "maximum_abs_phase_replay_tolerance": spec["replay_tolerance"],
        "max_volume_replay_abs_phase_difference": max(row["replay_max_abs_phase_difference"] for row in rows),
        "volume": summarize(rows, "volume"), "slice": summarize(rows, "slice"), "per_case": rows,
    }
    with args.output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overview", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--fd-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
