"""Local Cartesian FD comparison against saved Melting reference trajectories."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from examples.icemelting3d.ellipsoids import signed_distance, validate_parameters
from examples.icemelting3d.operator_reference import coefficients


def stencil(field, boundary):
    """Unscaled seven-point difference on a grid that includes the cube faces."""
    padded = jnp.pad(field, 1, mode=boundary)
    return (
        padded[:-2, 1:-1, 1:-1] + padded[2:, 1:-1, 1:-1]
        + padded[1:-1, :-2, 1:-1] + padded[1:-1, 2:, 1:-1]
        + padded[1:-1, 1:-1, :-2] + padded[1:-1, 1:-1, 2:] - 6 * field
    )


def make_initial(nodes, eps, iterations):
    @jax.jit
    def initial(parameters):
        axis = jnp.linspace(0.0, 1.0, nodes)
        points = jnp.stack(jnp.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        sdf = signed_distance(points, parameters, iterations)
        return jnp.tanh(sdf / (np.sqrt(2) * eps)).reshape((nodes,) * 3)

    return initial


def make_solver(times, dt, diffusion, bulk, drive, boundary):
    widths = np.diff(times)
    if not np.isfinite(dt) or dt <= 0 or np.any(widths <= 0):
        raise ValueError("Expected positive steps and increasing saved times")
    steps = int(round(widths[0] / dt))
    if steps < 1 or not np.allclose(widths, steps * dt, rtol=0, atol=1e-12):
        raise ValueError("The RK4 step must divide every saved time interval")
    # Inside [-1,1], the absolute reaction slope is bounded by 4*bulk+2*drive.
    # Combine it with the 3D diffusion spectral bound for explicit RK4.
    if dt * (12 * diffusion + 4 * bulk + 2 * drive) >= 2.78:
        raise ValueError("The RK4 step exceeds the diffusion/reaction stability bound")

    def rhs(field):
        return diffusion * stencil(field, boundary) + (1 - field**2) * (bulk * field - drive)

    @jax.jit
    def solve(initial):
        def advance(_, field):
            k1 = rhs(field)
            k2 = rhs(field + dt * k1 / 2)
            k3 = rhs(field + dt * k2 / 2)
            k4 = rhs(field + dt * k3)
            return field + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

        def snapshot(field, _):
            field = jax.lax.fori_loop(0, steps, advance, field)
            return field, field

        _, later = jax.lax.scan(snapshot, initial, None, length=len(times) - 1)
        return jnp.concatenate((initial[None], later), axis=0)

    return solve


def load_sample(path):
    with np.load(path, allow_pickle=False) as sample:
        return {key: sample[key] for key in sample.files}


def sampled_fields(fields, reference, nodes):
    result = {}
    for key, coordinate_key in (("phi", "points"), ("slice_phi", "slice_points")):
        coords = reference[coordinate_key]
        indices = np.rint(coords * (nodes - 1)).astype(int)
        if (np.any(indices < 0) or np.any(indices >= nodes)
                or not np.allclose(coords, indices / (nodes - 1), rtol=0, atol=1e-14)):
            raise ValueError(f"{coordinate_key} are not nodes of the {nodes}-point FD grid")
        result[key] = fields[(slice(None), *indices.T)]
    return result


def error(field, reference):
    difference = (field - reference).reshape(len(reference), -1)
    truth = reference.reshape(len(reference), -1)
    return {
        "phase_l2_percent": (100 * np.linalg.norm(difference, axis=1)
                             / np.linalg.norm(truth, axis=1)).tolist(),
        "pooled_phase_l2_percent": float(100 * np.linalg.norm(difference) / np.linalg.norm(truth)),
    }


def compare(fields, reference):
    result = {key: error(fields[key], reference[key]) for key in ("phi", "slice_phi")}
    difference = fields["slice_phi"] - reference["slice_phi"]
    band = np.abs(reference["slice_phi"]) <= 0.9
    result["slice_interface_band_phase_rmse"] = [
        float(np.sqrt(np.mean(row[mask] ** 2))) if mask.any() else None
        for row, mask in zip(difference, band)
    ]
    return result


def solid_fraction(fields):
    return np.mean(fields > 0, axis=(1, 2, 3))


def solve_fields(solver, initial):
    started = time.perf_counter()
    fields = np.asarray(solver(initial))
    seconds = time.perf_counter() - started
    if not np.isfinite(fields).all() or fields.min() < -1.000001 or fields.max() > 1.000001:
        raise ValueError("Nonfinite or out-of-range FD phase")
    return fields, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", required=True, nargs="+", type=int)
    parser.add_argument("--nodes", required=True, type=int)
    parser.add_argument("--dt", required=True, type=float)
    parser.add_argument("--time-refine", action="store_true")
    parser.add_argument("--base-fd", type=Path)
    parser.add_argument("--fem-case005", type=Path)
    parser.add_argument("--graph-controls", action="store_true")
    parser.add_argument("--save-full", action="store_true")
    args = parser.parse_args()

    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("Set JAX_PLATFORMS=cpu and JAX_ENABLE_X64=1")
    manifest = json.loads((args.bank / "manifest.json").read_text())
    declared_cases = set(manifest["monitor_indices"]) | set(manifest["test_indices"])
    if len(set(args.cases)) != len(args.cases) or not set(args.cases) <= declared_cases:
        raise ValueError("Supply distinct monitor or test case IDs from the manifest")
    identity = manifest["identity"]
    native_nodes = identity["grid"][0]
    if args.nodes < native_nodes or (args.nodes - 1) % (native_nodes - 1) != 0:
        raise ValueError("FD grid must contain the native diagnostic nodes")
    if args.graph_controls and args.nodes != native_nodes:
        raise ValueError("Graph controls require the same grid as the native reference")
    if args.fem_case005 is not None and 5 not in args.cases:
        raise ValueError("An archived FEM case 005 comparison requires case 005 in --cases")

    config = SimpleNamespace(
        sample=SimpleNamespace(**dict(zip(("Nx", "Ny", "Nz"), identity["grid"]))),
        physical=SimpleNamespace(**identity["physical"]),
        nondim=SimpleNamespace(**identity["nondim"]),
        nl=SimpleNamespace(**identity["nl"]),
    )
    mobility, bulk, drive, native_weight = coefficients(config)
    times = np.linspace(0, 1, identity["snapshots"])
    initial_field = make_initial(args.nodes, config.physical.eps_star,
                                 identity["initial"]["reference_sdf_iterations"])
    fd_diffusion = mobility * (args.nodes - 1)**2
    fine_dt = args.dt / 2 if args.time_refine else args.dt
    base_summary = None
    if args.base_fd is not None:
        base_summary = json.loads((args.base_fd / "summary.json").read_text())
        if (base_summary["bank"] != str(args.bank)
                or base_summary["nodes_per_axis"] >= args.nodes):
            raise ValueError("Base FD output must use a coarser grid and the same native bank")
    solver = make_solver(times, fine_dt, fd_diffusion, bulk, drive, "reflect")
    coarse_solver = (
        make_solver(times, args.dt, fd_diffusion, bulk, drive, "reflect")
        if args.time_refine else None
    )
    stride = (args.nodes - 1) // (native_nodes - 1)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {
        "bank": str(args.bank), "nodes_per_axis": args.nodes, "primary_dt": fine_dt,
        "time_seconds": (times * config.nondim.T_c).tolist(),
        "native_diffusion_ratio": native_weight / (native_nodes - 1)**2,
        "physics": identity["physical"], "nondimensionalization": identity["nondim"],
        "coefficients": {"mobility": mobility, "bulk": bulk, "drive": drive},
        "cases": [],
    }

    for index in args.cases:
        filename = f"condition_{index:03d}.npz"
        native = load_sample(args.bank / filename)
        parameters = np.asarray(manifest["parameters"][index])
        validate_parameters(parameters)
        np.testing.assert_array_equal(parameters, native["parameters"])
        np.testing.assert_array_equal(times, native["time"])
        started = time.perf_counter()
        initial = initial_field(jnp.asarray(parameters)).block_until_ready()
        initial_seconds = time.perf_counter() - started
        fields, seconds = solve_fields(solver, initial)
        samples = sampled_fields(fields, native, args.nodes)
        for key in samples:
            np.testing.assert_allclose(samples[key][0], native[key][0], rtol=0, atol=1e-12)
        positive_fraction = solid_fraction(fields)
        positive_on_native_grid = solid_fraction(fields[:, ::stride, ::stride, ::stride])
        record = {
            "case": index, "initial_seconds": initial_seconds, "solve_seconds": seconds,
            "fd_vs_direct_nonlocal": compare(samples, native),
            "fd_positive_fraction": positive_fraction.tolist(),
            "fd_positive_fraction_on_native_grid": positive_on_native_grid.tolist(),
            "native_positive_fraction": native["positive_fraction"].tolist(),
            "phase_range": [float(fields.min()), float(fields.max())],
        }
        if coarse_solver is not None:
            coarse, coarse_seconds = solve_fields(coarse_solver, initial)
            record["time_refinement"] = {
                "coarse_dt": args.dt, "coarse_solve_seconds": coarse_seconds,
                "full_grid": error(coarse, fields),
                "sampled": compare(sampled_fields(coarse, native, args.nodes), samples),
            }
            del coarse
        if base_summary is not None:
            base = load_sample(args.base_fd / filename)
            for key in ("parameters", "time", "points", "slice_points"):
                np.testing.assert_array_equal(base[key], native[key])
            field = ("spatial_refinement" if base_summary["primary_dt"] == fine_dt
                     else "spatial_and_temporal_refinement")
            record[field] = compare(base, samples)
        if index == 5 and args.fem_case005 is not None:
            fem = load_sample(args.fem_case005)
            for key in ("parameters", "time", "points", "slice_points"):
                np.testing.assert_array_equal(fem[key], native[key])
            record["fem_path"] = str(args.fem_case005)
            record["fd_vs_fem"] = compare(samples, fem)
            record["native_vs_fem"] = compare(native, fem)
        if args.graph_controls:
            metadata = json.loads(native["metadata_json"].item())
            matching_dt = metadata["refined_dt"]
            replay = make_solver(times, matching_dt, mobility * native_weight, bulk, drive, "edge")
            graph, replay_seconds = solve_fields(replay, initial)
            graph_samples = sampled_fields(graph, native, args.nodes)
            for key in graph_samples:
                np.testing.assert_allclose(graph_samples[key], native[key], rtol=0, atol=1e-8)
            np.testing.assert_array_equal(solid_fraction(graph), native["positive_fraction"])
            fd_vs_graph_full = error(fields, graph)
            del graph
            edge_solver = make_solver(times, fine_dt, fd_diffusion, bulk, drive, "edge")
            edge, _ = solve_fields(edge_solver, initial)
            edge_samples = sampled_fields(edge, native, args.nodes)
            record["graph_controls"] = {
                "native_replay_dt": matching_dt, "native_replay_seconds": replay_seconds,
                "native_replay": compare(graph_samples, native),
                "fd_vs_graph_full": fd_vs_graph_full,
                "local_weight_with_graph_boundary_vs_native": compare(edge_samples, native),
                "mirrored_vs_graph_boundary_with_local_weight": compare(samples, edge_samples),
                "boundary_only_full_grid": error(fields, edge),
            }
            del edge

        data = {
            **samples, **{key: native[key] for key in ("parameters", "time", "points", "slice_points")},
            "positive_fraction": positive_fraction, "positive_fraction_on_native_grid": positive_on_native_grid,
            "diffuse_fraction": ((fields + 1) / 2).mean(axis=(1, 2, 3)),
        }
        np.savez_compressed(args.output / filename, **data)
        if args.save_full:
            np.save(args.output / f"condition_{index:03d}_full.npy", fields)
        summary["cases"].append(record)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(f"case {index:03d}  IC {initial_seconds:.2f}s  solve {seconds:.2f}s  "
              f"pooled {record['fd_vs_direct_nonlocal']['phi']['pooled_phase_l2_percent']:.5f}%", flush=True)
        del fields


if __name__ == "__main__":
    main()
