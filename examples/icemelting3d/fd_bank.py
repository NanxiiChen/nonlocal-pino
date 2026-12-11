"""Assemble the qualified local finite-difference bank for Melting PINO."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np


FD_REFERENCE_KIND = "local_fd"
FD_SCHEME = "centered_7_point_reflected_neumann_rk4"


def _read_json(path):
    return json.loads(path.read_text())


def diagnostic_points(nodes, volume_axis_points):
    axis = np.linspace(0.0, 1.0, nodes)
    chosen = axis[np.linspace(0, nodes - 1, volume_axis_points).round().astype(int)]
    volume = np.stack(np.meshgrid(chosen, chosen, chosen, indexing="ij"), axis=-1).reshape(-1, 3)
    section = np.stack(np.meshgrid(axis, axis, axis[nodes // 2:nodes // 2 + 1],
                                   indexing="ij"), axis=-1).reshape(-1, 3)
    return volume, section


def validate_fd_sample(sample, index, parameters, times, points, slice_points):
    for key, expected in (("parameters", parameters), ("time", times),
                          ("points", points), ("slice_points", slice_points)):
        if not np.array_equal(sample[key], expected):
            raise ValueError(f"FD case {index}: mismatched {key}")

    for key, point_count in (("phi", len(points)), ("slice_phi", len(slice_points))):
        values = sample[key]
        if (values.shape != (len(times), point_count) or values.dtype != np.float64
                or not np.isfinite(values).all() or values.min() < -1.000001
                or values.max() > 1.000001):
            raise ValueError(f"FD case {index}: invalid phase array {key}")

    for key in ("positive_fraction", "diffuse_fraction"):
        values = sample[key]
        if (values.shape != times.shape or not np.isfinite(values).all()
                or np.any(values < -1e-12) or np.any(values > 1 + 1e-12)):
            raise ValueError(f"FD case {index}: invalid full-grid volume fraction {key}")

    if not np.array_equal(sample["positive_fraction"], sample["positive_fraction_on_native_grid"]):
        raise ValueError(f"FD case {index}: fractions must use the same native grid")


def validate_fd_qualification(manifest, dt, tolerance):
    identity = manifest["identity"]
    reference = manifest["reference"]
    if (reference["scheme"] != FD_SCHEME or reference["dtype"] != "float64"
            or identity["grid"] != [reference["nodes_per_axis"]] * 3
            or reference["dt_star"] != dt):
        raise ValueError("FD reference does not match the configured grid, method or time step")
    qualification = reference["qualification"]
    cases = qualification["cases"]
    checked_ids = [record["case"] for record in cases]
    if (not checked_ids or len(checked_ids) != len(set(checked_ids))
            or not set(checked_ids) <= set(manifest["test_indices"])
            or qualification["nodes_per_axis"] <= reference["nodes_per_axis"]
            or not 0 < qualification["dt_star"] < dt):
        raise ValueError("FD bank requires a matched space/time refinement study")
    errors = np.asarray([record["time_max_relative_l2"] for record in cases])
    spatial_errors = np.asarray([record["spatial_pooled_phase_relative_l2"] for record in cases])
    if (not np.isfinite(errors).all() or np.any(errors < 0) or np.any(errors >= tolerance)
            or not np.isfinite(spatial_errors).all() or np.any(spatial_errors < 0)):
        raise ValueError("FD bank did not pass its recorded time refinement gate")


def assemble(native_bank, fd_dirs, qualification_path, output, time_tolerance):
    """Publish only a complete, pointwise-paired 2-monitor/64-test FD bank."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    native_bank = native_bank.resolve()
    native = _read_json(native_bank / "manifest.json")
    identity = native["identity"]
    if identity["monitor_conditions"] != 2 or identity["test_conditions"] != 64:
        raise ValueError("Expected the frozen 2-monitor and 64-test ellipsoid manifest")
    indices = native["monitor_indices"] + native["test_indices"]
    if indices != list(range(66)) or len(native["parameters"]) != len(indices):
        raise ValueError("Native manifest IDs, split or condition count are inconsistent")

    qualification = _read_json(qualification_path)
    fine = qualification["refinement_255"]
    nodes = identity["grid"][0]
    times = np.linspace(0.0, 1.0, identity["snapshots"])
    physical_times = (times * identity["nondim"]["T_c"]).tolist()
    primary_dt = qualification["cohort_128"]["dt_star"]
    if (Path(qualification["direct_reference_bank"]).resolve() != native_bank
            or Path(fine["bank"]).resolve() != native_bank
            or fine["physics"] != identity["physical"]
            or fine["nondimensionalization"] != identity["nondim"]
            or fine["time_seconds"] != physical_times
            or qualification["physical_times_s"] != physical_times
            or [record["case"] for record in qualification["cohort_128"]["per_case"]]
                != native["test_indices"]
            or not np.isfinite(time_tolerance) or time_tolerance <= 0):
        raise ValueError("FD qualification does not describe the frozen native cohort")
    cases = []
    for record in fine["cases"]:
        if record["time_refinement"]["coarse_dt"] != primary_dt:
            raise ValueError("FD qualification must halve the bank's time step")
        cases.append({
            "case": record["case"],
            "time_max_relative_l2": max(record["time_refinement"]["full_grid"]["phase_l2_percent"]) / 100,
            "spatial_pooled_phase_relative_l2":
                record["spatial_refinement_same_dt"]["phi"]["pooled_phase_l2_percent"] / 100,
        })

    records = {}
    for fd_dir in fd_dirs:
        source = _read_json(fd_dir / "summary.json")
        if (Path(source["bank"]).resolve() != native_bank
                or source["nodes_per_axis"] != nodes or source["primary_dt"] != primary_dt
                or source["physics"] != identity["physical"]
                or source["nondimensionalization"] != identity["nondim"]
                or source["time_seconds"] != physical_times):
            raise ValueError(f"FD source does not match the qualified bank: {fd_dir}")
        for record in source["cases"]:
            index = record["case"]
            if index in records:
                raise ValueError(f"Duplicate FD case {index}")
            records[index] = fd_dir / f"condition_{index:03d}.npz", record

    if sorted(records) != indices:
        raise ValueError(f"Expected exactly case IDs {indices}; received {sorted(records)}")
    manifest = {
        "identity": identity,
        "parameters": native["parameters"],
        "monitor_indices": native["monitor_indices"],
        "test_indices": native["test_indices"],
        "grid_order": native["grid_order"],
        "selection": "Frozen ellipsoids used for evaluation and never as evolved training labels.",
        "reference_kind": FD_REFERENCE_KIND,
        "reference": {
            "scheme": FD_SCHEME,
            "dtype": "float64",
            "nodes_per_axis": nodes,
            "dt_star": primary_dt,
            "paired_native_bank": str(native_bank),
            "qualification": {
                "scope": "Representative paired space/time refinement on the listed test cases.",
                "source": str(qualification_path.resolve()),
                "nodes_per_axis": fine["nodes_per_axis"],
                "dt_star": fine["primary_dt"],
                "cases": cases,
            },
        },
    }
    validate_fd_qualification(manifest, primary_dt, time_tolerance)
    points, section = diagnostic_points(nodes, identity["evaluation_axis_points"])
    with tempfile.TemporaryDirectory(prefix=".melting-fd-", dir=output.parent) as staging:
        bank = Path(staging) / "bank"
        bank.mkdir()
        for index in indices:
            path, record = records[index]
            with (np.load(path, allow_pickle=False) as fd,
                  np.load(native_bank / path.name, allow_pickle=False) as direct):
                validate_fd_sample(fd, index, np.asarray(manifest["parameters"][index]),
                                   times, points, section)
                for key in ("phi", "slice_phi"):
                    np.testing.assert_allclose(fd[key][0], direct[key][0], rtol=0, atol=1e-12,
                                               err_msg=f"FD case {index}: canonical initial phase")
                np.testing.assert_array_equal(fd["positive_fraction"], record["fd_positive_fraction"])
                low, high = record["phase_range"]
                if not -1.000001 <= low <= high <= 1.000001:
                    raise ValueError(f"FD case {index}: invalid full-grid phase range")
            shutil.copyfile(path, bank / path.name)
        (bank / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        bank.rename(output)
    print(f"Assembled {len(indices)} qualified FD conditions at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-bank", type=Path, required=True)
    parser.add_argument("--fd-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-tolerance", type=float, required=True)
    args = parser.parse_args()
    assemble(args.native_bank, args.fd_dirs, args.qualification, args.output, args.time_tolerance)


if __name__ == "__main__":
    main()
