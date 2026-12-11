"""Prepare the FD128-ranked melting gallery and matched solid-fraction histories."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.prepare_ranked_main_fields import REPO, error, read, select, write
from scripts.prepare_ranked_main_meshes import prepare as extract_surfaces
from scripts.render_melting_solid_fraction import N, SECONDS, frozen_predictor

SPEC = REPO / "artifacts/melting_main_figure.json"
REFERENCE_KIND = "Independent local finite differences (FD128)"


def rank(reassessment, spec, fd_bank):
    manifest = read(fd_bank / "manifest.json")
    scores = read(reassessment)
    if scores["checkpoint"] != spec["checkpoint"] or scores["fd_nodes_per_axis"] != N:
        raise ValueError("Expected the selected checkpoint on the qualified FD128 cohort")
    records = []
    replay_errors = []
    for row in scores["per_case"]:
        sample = row["case"]
        reference = fd_bank / f"condition_{sample:03d}.npz"
        cached = REPO / row["prediction_fields"]
        archived = Path(row["archived_prediction"])
        with (np.load(reference, allow_pickle=False) as ref,
              np.load(cached, allow_pickle=False) as saved,
              np.load(archived, allow_pickle=False) as original):
            for key in ("points", "parameters", "time"):
                np.testing.assert_array_equal(ref[key], original[key])
                np.testing.assert_array_equal(ref[key], saved[key])
            np.testing.assert_array_equal(ref["slice_points"], saved["slice_points"])
            np.testing.assert_array_equal(ref["parameters"], manifest["parameters"][sample])
            np.testing.assert_array_equal(original["prediction"], saved["prediction"])
            gap = float(np.max(np.abs(saved["replay"] - original["prediction"])))
            pooled = error(original["prediction"], ref["phi"])
            np.testing.assert_allclose(pooled, row["volume"]["fd"]["pooled_percent"] / 100,
                                       rtol=0, atol=1e-13)
            if not np.isfinite(gap) or gap > spec["replay_tolerance"]:
                raise ValueError(f"Saved checkpoint replay differs at case {sample}")
            replay_errors.append(gap)
        records.append(dict(index=sample, reference=str(reference), prediction=str(archived),
                            slice_prediction=str(cached), error=pooled))
    if [r["index"] for r in records] != manifest["test_indices"] or len(records) != 64:
        raise ValueError("FD gallery requires the entire 64-ellipsoid test cohort")
    return records, max(replay_errors)


def prepare_fields(out, fd_bank, reassessment, historical):
    spec = read(SPEC)
    records, replay_error = rank(reassessment, spec, fd_bank)
    selected = select(records)
    axis = np.linspace(0, 1, N, dtype=np.float32)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    predict = None
    dense_checks = []
    for row in selected:
        sample = row["index"]
        name = f"melting_dense_{sample:03d}.npz"
        dense_path = out / name
        archived = historical / name
        with np.load(row["slice_prediction"], allow_pickle=False) as saved:
            sampled = np.rint(saved["points"] * (N - 1)).astype(int)
            mask = np.ravel_multi_index(sampled.T, (N,) * 3)
            np.testing.assert_array_equal(points[mask], saved["points"].astype(np.float32))
            if dense_path.is_file():
                input_file = dense_path
            elif archived.is_file():
                input_file = archived
            else:
                input_file = None
            if input_file is not None:
                with np.load(input_file, allow_pickle=False) as dense:
                    np.testing.assert_array_equal(dense["axis"], axis)
                    np.testing.assert_array_equal(dense["time"], saved["time"])
                    cube = dense["phi"]
            else:
                if predict is None:
                    predict, _ = frozen_predictor(spec)
                cube = predict(saved["parameters"], points).reshape((5, N, N, N))
            if cube.shape != (5, N, N, N) or not np.isfinite(cube).all() or cube.min() < -1 or cube.max() > 1:
                raise ValueError(f"Invalid PINO cube for case {sample}")
            gap = float(np.max(np.abs(cube.reshape(5, -1)[:, mask] - saved["prediction"])))
            slice_gap = float(np.max(np.abs(cube[:, :, :, spec["slice_index"]].reshape(5, -1)
                                            - saved["slice_prediction"])))
            if max(gap, slice_gap) > spec["replay_tolerance"]:
                raise ValueError(f"Selected dense PINO field failed replay: {sample}")
            # The surfaces use the dense cube while the displayed slice uses the qualified slice replay.
            np.savez_compressed(dense_path, phi=cube, axis=axis, time=saved["time"],
                                slice_prediction=saved["slice_prediction"])
        dense_checks.append(dict(index=sample, path=str(dense_path),
                                 full_volume_replay_max_abs=gap, slice_replay_max_abs=slice_gap))
    audit = out / "melting_replay_audit.json"
    write(audit, dict(original_pointwise_tolerance_passed=True, backend="gpu",
                      frozen_case_count=64, maximum_sampled_replay_abs_phi=replay_error,
                      tolerance=spec["replay_tolerance"], dense_checks=dense_checks,
                      source_reassessment=str(reassessment)))
    write(out / "melting_ranking.json", dict(checkpoint=spec["checkpoint"], config=spec["config"],
          reference_manifest=str(fd_bank / "manifest.json"), reference_kind=REFERENCE_KIND,
          count=64, replay_audit=str(audit), backend="gpu", records=records, selected=selected))
    extract_surfaces(out)
    return records


def prepare_occupancy(records, fd_bank, pino_csv, output):
    """Pair the qualified full-grid PINO node counts with the local FD counts."""
    with pino_csv.open(newline="") as file:
        older = list(csv.DictReader(file))
    keys = ("sample_id", "time_s", "nodes", "pino_positive_nodes", "pino_solid_fraction",
            "diagnostic_nodes", "pino_diagnostic_positive_nodes")
    order = [(row["index"], t) for row in records for t in SECONDS]
    if [(int(row["sample_id"]), float(row["time_s"])) for row in older] != order:
        raise ValueError("PINO positive-node archive does not match all FD geometries and times")
    rows = []
    for k, row in enumerate(records):
        with (np.load(row["reference"], allow_pickle=False) as fd,
              np.load(row["prediction"], allow_pickle=False) as pin):
            fd_counts = fd["positive_fraction"] * N**3
            if np.any(fd_counts != np.rint(fd_counts)):
                raise ValueError("FD positive fraction is not an integral count on the matching cube")
            for j in range(5):
                existing = older[5 * k + j]
                if int(existing["pino_diagnostic_positive_nodes"]) != np.count_nonzero(pin["prediction"][j] > 0):
                    raise ValueError(f"PINO positive-node archive failed a diagnostic replay: {row['index']}")
                rows.append(dict({key: existing[key] for key in keys},
                                 fd_positive_nodes=int(fd_counts[j]), fd_solid_fraction=fd_counts[j] / N**3,
                                 fd_diagnostic_positive_nodes=int(np.count_nonzero(fd["phi"][j] > 0))))
    with output.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(output.with_suffix(".json"), dict(
        definition="Equal-node volume fraction count(phi > 0) / 128³ on the same full cubes.",
        reference=REFERENCE_KIND, reference_code="examples/icemelting3d/fd_reference.py",
        manifest=str(fd_bank / "manifest.json"), archived_pino_count_table=str(pino_csv),
        config=read(SPEC)["config"], checkpoint=read(SPEC)["checkpoint"], seed=43, step=10000,
        reference_resolution_quantum=1/N**3, case_count=64, observations=len(rows),
        recovery="Reuse qualified published PINO 128³ positive-node counts and verify all diagnostic-node counts.",
        redraw="PYTHONPATH=.:src:/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_melting_solid_fraction --assets assets/pino-case-coverage",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd-bank", type=Path, required=True)
    parser.add_argument("--reassessment", type=Path, required=True)
    parser.add_argument("--historical-fields", type=Path, required=True)
    parser.add_argument("--pino-counts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = args.output.resolve()
    out = base / "fields"
    out.mkdir(parents=True, exist_ok=True)
    records = prepare_fields(out, args.fd_bank.resolve(), args.reassessment.resolve(),
                             args.historical_fields.resolve())
    prepare_occupancy(records, args.fd_bank.resolve(), args.pino_counts.resolve(),
                      base / "icemelting3d-solid-fraction")
    from scripts.render_ranked_main_figures import render_from_spec

    spec = read(SPEC)
    spec["reference_kind"] = REFERENCE_KIND
    spec["reference_interface_label"] = "reference interface"
    report = render_from_spec("melting", out, spec, output_dir=base)
    report.update(reference_kind=REFERENCE_KIND, reference_manifest=str(args.fd_bank.resolve() / "manifest.json"),
                  field_archive=str(out), replay_audit=str(out / "melting_replay_audit.json"),
                  surface_audit=str(out / "melting_meshes.json"))
    write(base / "melting_figure.json", report)


if __name__ == "__main__":
    main()
