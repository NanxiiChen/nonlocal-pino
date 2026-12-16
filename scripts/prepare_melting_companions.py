"""Recover the featured Ice melting model's central slices and solid fractions."""
import argparse
import os
from pathlib import Path
from shlex import join
from time import monotonic

import numpy as np

from nonlocal_pinn.training.runtime import configure_gpu_policy
from scripts.prepare_ranked_main_fields import REPO, error, read, write
from scripts.render_melting_electropolish_errors import digest
from scripts.render_melting_solid_fraction import frozen_predictor


def prepare(table, output):
    started = monotonic()
    case, = (row for row in read(table)["rows"] if row["example"] == "icemelting3d")
    source = REPO / case["gallery"]["source_receipt"]
    main = read(source)
    spec = read(main["input_spec"])
    audit = read(main["replay_audit"])
    sha = digest(case["checkpoint"])
    if not (case["checkpoint"] == main["checkpoint"] == spec["checkpoint"]
            and sha == case["checkpoint_sha256"] == main["checkpoint_sha256"] == audit["checkpoint_sha256"]
            and main["config"] == spec["config"]
            and main["reference_kind"] == spec["reference_kind"] == "Independent local finite differences (FD128)"
            and audit["original_pointwise_tolerance_passed"]):
        raise ValueError("Checkpoint or FD evaluation differs from the featured Ice melting gallery")
    ids = list(range(2, 66))
    known = {row["index"]: Path(row["path"]) for row in audit["dense_checks"]}
    if ([row["index"] for row in main["records"]] != ids
            or [row["id"] for row in case["scores"]] != ids
            or list(known) != [row["id"] for row in case["gallery"]["ranking"]]):
        raise ValueError("Unexpected held-out samples or archived dense field IDs")
    n, z, tol = spec["surface_axis_points"], spec["slice_index"], spec["replay_tolerance"]
    times = np.array(spec["times"])
    np.testing.assert_array_equal(times, np.linspace(0, 1, 5))
    np.testing.assert_array_equal(times * 5, case["gallery"]["times"])
    if (n, z, spec["slice_z"], tol) != (128, 64, 64 / 127, audit["tolerance"]):
        raise ValueError("The ranked replay grid or tolerance changed")
    axis = np.linspace(0, 1, n, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    points = grid.reshape(-1, 3)
    plane = grid[:, :, z].reshape(-1, 3)
    idx = np.rint(np.linspace(0, n-1, 24)).astype(int)
    diagnostic = np.ravel_multi_index(np.meshgrid(idx, idx, idx, indexing="ij"), (n,)*3).ravel()
    training = read(main["config"])["train"]
    execution = read(Path(main["checkpoint"]).parent / "execution.json")
    if (training["iterations"] != case["checkpoint_step"] or training["seed"] != spec["runtime_seed"]
            or execution["xla_flags"] != audit["xla_flags"]
            or os.environ["XLA_FLAGS"] != execution["xla_flags"]):
        raise ValueError("Require the same endpoint, runtime seed and XLA flags as the main gallery")
    configure_gpu_policy(training["gpu_policy"])
    predict, backend = frozen_predictor(spec)
    if backend["frozen_code_sha256"] != audit["frozen_code_sha256"]:
        raise ValueError("The archived predictor differs from the main gallery replay")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for row, score in zip(main["records"], case["scores"], strict=True):
        sample = row["index"]
        target = output / f"condition_{sample:03d}.npz"
        with np.load(row["prediction"], allow_pickle=False) as saved, np.load(row["reference"], allow_pickle=False) as fd:
            for key in ("parameters", "points", "time"):
                np.testing.assert_array_equal(saved[key], fd[key])
            np.testing.assert_array_equal(saved["time"], times)
            np.testing.assert_array_equal(saved["points"].astype(np.float32), points[diagnostic])
            np.testing.assert_array_equal(fd["slice_points"].astype(np.float32), plane)
            original = saved["prediction"]
            np.testing.assert_allclose([error(original, fd["phi"]), error(original[-1], fd["phi"][-1])],
                                       [score["pooled"], score["terminal"]], rtol=0, atol=1e-12)
            if sample in known:
                with np.load(known[sample], allow_pickle=False) as cache:
                    np.testing.assert_array_equal(cache["axis"], axis)
                    np.testing.assert_array_equal(cache["time"], times)
                    if str(cache["checkpoint_sha256"]) != sha:
                        raise ValueError(f"Wrong cached checkpoint for sample {sample}")
                    dense = cache["phi"].reshape(len(times), -1)
                    np.testing.assert_array_equal(dense[:, z::n], cache["slice_prediction"])
            else:
                dense = predict(saved["parameters"], points)
            if (dense.shape != (len(times), n**3) or not np.isfinite(dense).all()
                    or dense.min() < -1 or dense.max() > 1):
                raise ValueError(f"Invalid physical field for sample {sample}")
            replay = dense[:, diagnostic]
            gap = float(np.max(np.abs(replay - original)))
            if gap > tol:
                raise ValueError(f"Original volume replay mismatch at sample {sample}: {gap}")
            counts = np.count_nonzero(dense > 0, axis=1)
            # The flat index is (x * n + y) * n + z in the main gallery.
            slices = dense[:, z::n]
            np.savez_compressed(target, points=saved["points"], time=times, parameters=saved["parameters"],
                                slice_points=fd["slice_points"], slice_prediction=slices, replay=replay,
                                positive_nodes=counts, positive_fraction=counts / n**3, checkpoint_sha256=sha)
        records.append(dict(**row, slice_prediction=str(target.resolve()), sha256=digest(target),
                            replay_max_abs=gap))
        print(f"ID {sample} | max replay gap {gap:.3g} | {monotonic()-started:.1f}s", flush=True)
    command = join(["env", "OPENBLAS_NUM_THREADS=1", "XLA_PYTHON_CLIENT_PREALLOCATE=false",
                    "PYTHONPATH=.:src:scripts:/tmp/pino-pdf-audit", f"XLA_FLAGS={execution['xla_flags']}",
                    ".venv/bin/python", "-B", "-m", "scripts.prepare_melting_companions",
                    "--table", str(table), "--output", str(output)])
    write(output / "manifest.json", dict(
        checkpoint=case["checkpoint"], checkpoint_sha256=sha, config=spec["config"],
        seed=spec["runtime_seed"], step=case["checkpoint_step"], source_figure=str(source),
        source_figure_sha256=digest(source), reference=spec["reference_kind"], records=records,
        method="Count positive PINO nodes in each full 128³ cube and extract the XY plane at index 64.",
        archived_full_field_ids=sorted(known), new_forward_only_ids=sorted(set(ids)-known.keys()),
        times_seconds=case["gallery"]["times"], replay_tolerance=tol,
        max_diagnostic_grid_replay_abs_phi=max(row["replay_max_abs"] for row in records),
        duration_seconds=monotonic()-started, command=command, **backend))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    prepare(**vars(parser.parse_args()))
