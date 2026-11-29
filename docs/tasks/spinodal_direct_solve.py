"""Run a single independent CPU direct trajectory on a frozen Spinodal case."""

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import gmsh
import numpy as np
import scipy
from ml_collections import ConfigDict
from scipy import sparse
from scipy.spatial import cKDTree

from examples.confined_ch2d.geometry import _generate, quadrature, visible_pairs
from examples.confined_ch2d.native_reference import native, native_matrix
from examples.confined_ch2d.problem import initial_field


def read_json(path):
    return json.loads(path.read_text())


def read_fields(path, keys):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in keys}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def graph(points, volumes, holes, delta, use_visibility):
    pairs = cKDTree(points).query_pairs(delta, output_type="ndarray")
    visible = visible_pairs(points, pairs, holes)
    used = pairs[visible] if use_visibility else pairs
    i, j = used.T
    distance = np.linalg.norm(points[j] - points[i], axis=1)
    kernel = 120 / (np.pi * delta**4) * (1 - distance / delta)**2
    off = sparse.csr_matrix(
        (np.r_[kernel * volumes[j], kernel * volumes[i]], (np.r_[i, j], np.r_[j, i])),
        shape=(len(points), len(points)),
    )
    A = sparse.diags(np.asarray(off.sum(axis=1)).ravel()) - off
    return A, pairs, visible


def max_abs(array):
    return float(np.max(np.abs(array), initial=0.0))


def assert_same_graph(first, second):
    np.testing.assert_allclose(max_abs((first - second).data), 0, atol=2e-10)


def run(args):
    start = time.perf_counter()
    manifest = read_json(args.native_bank / "manifest.json")
    spec = manifest["specification"]
    if (manifest["status"] != "passed" or args.index not in manifest["test_indices"]
            or spec["nl"]["kernel"] != "quadratic_visible"):
        raise ValueError("A passed historical quadratic-kernel validation case is required")
    record = manifest["conditions"][args.index]
    src = args.native_bank / record["file"]
    if record["index"] != args.index or not src.resolve().is_relative_to(args.native_bank.resolve()):
        raise ValueError("Invalid reference bank case")
    old = read_fields(src, ("holes", "points", "volumes", "mesh_points", "mesh_cells",
                            "time", "neighbors", "coefficients", "phi", "mu"))
    holes = old["holes"]
    np.testing.assert_array_equal(holes, record["holes"])
    if not np.isfinite([args.h, args.delta, args.max_step, args.rtol]).all() or min(
        args.h, args.delta, args.max_step, args.rtol
    ) <= 0:
        raise ValueError("Positive horizon, mesh scale, max step and relative tolerance required")

    c = ConfigDict({key: spec[key] for key in ("geometry", "physical", "initial", "nl", "reference")})
    c.geometry.holes = holes.tolist()
    c.geometry.mesh_size = args.h
    c.nl.delta = args.delta
    np.testing.assert_array_equal(old["time"], np.linspace(0, c.physical.terminal_time, c.reference.snapshots))

    output = args.output / f"{args.index}"
    output.mkdir(parents=True, exist_ok=False)
    mesh_start = time.perf_counter()
    if args.h == spec["geometry"]["mesh_size"]:
        vertices, cells = old["mesh_points"], old["mesh_cells"]
    else:
        vertices, cells = _generate(c, args.h, output / "mesh.msh", arrays=True)
    points, volumes = quadrature(vertices, cells)
    if args.h == spec["geometry"]["mesh_size"]:
        np.testing.assert_array_equal(points, old["points"])
        np.testing.assert_array_equal(volumes, old["volumes"])
    mesh_seconds = time.perf_counter() - mesh_start

    if args.audit_ordered:
        # Check the batched assembly against both the historical stored rows
        # and the independent original ordered-row implementation.
        old_config = ConfigDict(spec)
        old_config.geometry.holes = holes.tolist()
        reference, _, _ = graph(old["points"], old["volumes"], holes, spec["nl"]["delta"], True)
        i = np.broadcast_to(np.arange(len(old["points"]))[:, None], old["neighbors"].shape)
        off = sparse.csr_matrix((old["coefficients"].ravel(), (i.ravel(), old["neighbors"].ravel())),
                                shape=reference.shape)
        assert_same_graph(reference, sparse.diags(np.asarray(off.sum(axis=1)).ravel()) - off)
        assert_same_graph(reference, native_matrix(old["points"], old["volumes"], old_config))

    assemble_start = time.perf_counter()
    A, pairs, visible = graph(points, volumes, holes, args.delta, args.visibility == "visible")
    if sparse.csgraph.connected_components(A, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected regional graph")
    weighted = sparse.diags(volumes) @ A
    graph_checks = dict(exchange=max_abs((weighted - weighted.T).data),
                        constants=max_abs(A @ np.ones(len(points))),
                        weighted_conservation=max_abs(A.T @ volumes))
    if (graph_checks["constants"] > 1e-8 or graph_checks["exchange"] > 1e-11
            or graph_checks["weighted_conservation"] > 1e-10):
        raise ValueError(f"Graph invariants failed: {graph_checks}")
    assemble_seconds = time.perf_counter() - assemble_start
    print(f"{args.index} n={len(points)} directed_pairs={A.nnz-len(points)} starting BDF", flush=True)
    solution = native(c, points, volumes, A, args.max_step, args.rtol)
    np.testing.assert_allclose(solution["phi"][0], initial_field(points, c, xp=np), rtol=0, atol=1e-14)
    for key in ("phi", "mu", "mass", "energy"):
        if not np.isfinite(solution[key]).all():
            raise ValueError(f"Nonfinite {key} in {args.index}")
    drift = max_abs(solution["mass"] - solution["mass"][0])
    increase = max(0.0, float(np.diff(solution["energy"]).max()))
    if max(drift, increase) > 1e-9:
        raise ValueError(f"Physical invariant check failed: mass drift {drift}, energy increase {increase}")

    np.savez_compressed(output / "fields.npz", points=points, volumes=volumes,
                        vertices=vertices, cells=cells, holes=holes, time=old["time"],
                        pairs=pairs, visible=visible, **solution)
    source_files = ("docs/tasks/spinodal_direct_solve.py", "examples/confined_ch2d/native_reference.py",
                    "examples/confined_ch2d/geometry.py", "examples/confined_ch2d/problem.py")
    metadata = dict(
        index=args.index, h=args.h, delta=args.delta, max_step=args.max_step,
        rtol=args.rtol, atol=args.rtol * .01, visibility=args.visibility, native_field=str(src),
        sources={name: sha256(Path(name)) for name in source_files},
        native_sha256=sha256(src), specification=spec,
        points=len(points), pairs=(A.nnz - len(points)) // 2,
        assembly_audited_against_ordered_and_saved_baseline=args.audit_ordered,
        graph_checks=graph_checks, mass_drift=drift, energy_max_increase=increase,
        mesh_seconds=mesh_seconds, assembly_seconds=assemble_seconds,
        bdf_seconds=solution["seconds"], elapsed_seconds=time.perf_counter() - start,
        process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__, gmsh=gmsh.__version__,
        platform=platform.platform(),
    )
    (output / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: metadata[key] for key in (
        "index", "h", "delta", "points", "bdf_seconds", "elapsed_seconds", "process_peak_rss_mib",
    )}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--h", type=float, required=True)
    parser.add_argument("--delta", type=float, required=True)
    parser.add_argument("--max-step", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--visibility", choices=("visible", "radial"), required=True)
    parser.add_argument("--audit-ordered", action="store_true")
    run(parser.parse_args())
