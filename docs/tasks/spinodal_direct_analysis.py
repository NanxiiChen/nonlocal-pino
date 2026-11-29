"""Compare direct Spinodal trajectories at the qualified FEM's saved queries."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ml_collections import ConfigDict
from scipy.integrate import quad
from scipy.spatial import cKDTree

from docs.tasks.spinodal_direct_solve import read_fields, read_json, sha256
from docs.tasks.spinodal_reference_gap_diagnostic import symbol
from examples.confined_ch2d.problem import initial_field

FIELDS = ("points", "volumes", "holes", "time", "phi", "mu", "mass", "energy")
BAND = .06
DEVELOPMENT = (1024, 1031)
HELD_OUT = tuple(range(1025, 1031))


def clearances(points, holes, geometry):
    """Closest ellipse point in the point's quadrant, plus exact hole distances."""
    x, y = np.abs(points - np.asarray(geometry["center"])).T
    a, b = geometry["axes"]
    low, high = np.zeros_like(x), np.full_like(x, np.pi / 2)
    for _ in range(54):
        angle = (low + high) / 2
        sin, cos = np.sin(angle), np.cos(angle)
        # Derivative of squared distance divided by 2 sin(angle) cos(angle).
        # This expression increases on the first quadrant.
        sign = b*b - a*a + a*x/cos - b*y/sin
        low, high = np.where(sign < 0, angle, low), np.where(sign < 0, high, angle)
    angle = (low + high) / 2
    outer = np.hypot(x - a * np.cos(angle), y - b * np.sin(angle))
    hole = np.min(np.linalg.norm(points[:, None] - holes[None, :, :2], axis=2)
                  - holes[None, :, 2], axis=1)
    if np.any(hole < -1e-12) or np.any((x/a)**2+(y/b)**2 > 1+1e-12):
        raise ValueError("Expected points inside the analytic fluid domain")
    return outer, hole


def regions(outer, hole):
    wall = np.minimum(outer, hole) <= BAND
    return {"all": np.ones(len(outer), dtype=bool), "inner": ~wall, "wall": wall,
            "outer_wall": wall & (outer <= hole), "hole_wall": wall & (hole < outer)}


def reconstruction(points, queries, holes, order=2):
    """Visible-neighbor weighted least squares, exact on degree-two polynomials."""
    if np.array_equal(points, queries):
        return np.arange(len(points))[:, None], np.ones((len(points), 1))
    distance, indices = cKDTree(points).query(queries, k=36)
    z = points[indices] - queries[:, None]
    length2 = np.sum(z*z, axis=2)
    visible = np.ones(indices.shape, dtype=bool)
    for x, y, radius in holes:
        t = np.clip(np.sum((np.array([x, y]) - queries)[:, None]*z, axis=2) /
                    np.maximum(length2, np.finfo(float).tiny), 0, 1)
        projected = queries[:, None] + t[..., None] * z
        visible &= np.sum((projected - [x, y])**2, axis=2) >= radius**2
    k = 16 if order == 2 else 24
    positions = np.argsort(~visible, axis=1, kind="stable")[:, :k]
    if not np.take_along_axis(visible, positions, axis=1).all():
        raise ValueError("Too few visible reconstruction neighbors")
    indices = np.take_along_axis(indices, positions, axis=1)
    distance = np.take_along_axis(distance, positions, axis=1)
    x, y = np.moveaxis((points[indices] - queries[:, None]) / distance[:, -1, None, None], -1, 0)
    cols = [np.ones_like(x), x, y, x*x, x*y, y*y]
    if order == 3:
        cols += [x**3, x*x*y, x*y*y, y**3]
    weight = np.exp(-2 * (distance / distance[:, -1, None])**2)
    design = np.stack(cols, axis=2)
    matrix = np.sqrt(weight)[..., None] * design
    if np.max(np.linalg.cond(matrix)) > 1e4:
        raise ValueError("Ill-conditioned reconstruction stencil")
    coefficients = np.linalg.pinv(matrix)[:, 0] * np.sqrt(weight)
    np.testing.assert_allclose(np.einsum("ij,ijk->ik", coefficients, design),
                               np.eye(len(cols))[np.zeros(len(queries), dtype=int)], atol=1e-11)
    exact = distance[:, 0] < 1e-14
    coefficients[exact] = 0
    coefficients[exact, 0] = 1
    return indices, coefficients


def project(field, operator):
    indices, weights = operator
    return np.einsum("tij,ij->ti", field[:, indices], weights)


def relative(candidate, reference, measures):
    if candidate.shape != reference.shape or not len(measures) or np.any(measures <= 0):
        raise ValueError("Relative norm requires common fields and positive nonempty weights")
    difference2 = (candidate-reference)**2 * measures
    reference2 = reference**2 * measures
    return dict(pooled=float(np.sqrt(difference2.sum()/reference2.sum())),
                by_time=np.sqrt(difference2.sum(axis=1)/reference2.sum(axis=1)).tolist(),
                numerator=float(difference2.sum()), denominator=float(reference2.sum()))


def compare(candidate, reference, measures, masks):
    return {
        name: {
            field: relative(candidate[field][start:, mask], reference[field][start:, mask], measures[mask])
            for field, start in (("phi", 0), ("mu", 1))
        }
        for name, mask in masks.items()
    }


def percentiles(values):
    return dict(zip(("min", "p05", "median", "p95", "max"),
                    np.percentile(values, [0, 5, 50, 95, 100]).tolist(), strict=True))


def moments(data, spec, delta, visibility):
    points, volumes, holes = (data[key] for key in ("points", "volumes", "holes"))
    outer, hole = clearances(points, holes, spec["geometry"])
    clearance = np.minimum(outer, hole)
    tree = cKDTree(points)
    nn = tree.query(points, k=2)[0][:, 1]
    pairs = data["pairs"][data["visible"]] if visibility == "visible" else data["pairs"]
    undirected_i, undirected_j = pairs.T
    i, j = np.r_[undirected_i, undirected_j], np.r_[undirected_j, undirected_i]
    x, y = (points[j] - points[i]).T
    r = np.hypot(x, y)
    measure = volumes[j] * 120/(np.pi*delta**4) * (1-r/delta)**2
    counts = np.bincount(i, minlength=len(points))
    # From full-disk integration of the quadratic radial kernel:
    # m0 = 20/delta^2, m1 = 0, m2 = 2I, integral r^4*K = (10/7)*delta^2.
    scalar0, first_x, first_y, xx, xy, yy, scalar4 = [
        np.bincount(i, weights=measure*f, minlength=len(points))
        for f in (np.ones_like(r), x, y, x*x, x*y, y*y, r**4)
    ]
    masks = regions(outer, hole)
    masks["full_horizon_interior"] = clearance > delta
    masks["truncated_horizon"] = clearance <= delta
    samples = np.asarray(spec["initial"]["waves"])
    kvec = np.pi*samples[:, :2]/spec["geometry"]["axes"]
    amplitude = spec["initial"]["amplitude"]*samples[:, 2]
    mode = np.cos((points-spec["geometry"]["center"]) @ kvec.T+samples[:, 3])*amplitude
    p0 = mode.sum(axis=1)
    local = mode @ np.sum(kvec**2, axis=1)
    full_ball = mode @ np.array([symbol(k, delta) for k in np.linalg.norm(kvec, axis=1)])
    discrete = np.bincount(i, weights=measure*(p0[i]-p0[j]), minlength=len(points))
    out = {}
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"Missing graph nodes in {name}")
        out[name] = dict(
            nodes=int(mask.sum()), area_fraction=float(volumes[mask].sum()/volumes.sum()),
            nearest_center=percentiles(nn[mask]), neighbors=percentiles(counts[mask]),
            zero_moment_offdiag_ratio=percentiles(scalar0[mask]*delta**2/20),
            zero_moment_with_self_ratio=percentiles(
                (scalar0[mask]+120/(np.pi*delta**4)*volumes[mask])*delta**2/20),
            first_moment_delta_scaled=percentiles(delta*np.hypot(first_x[mask], first_y[mask])),
            second_moment_trace_over_4=percentiles((xx[mask]+yy[mask])/4),
            second_moment_frobenius_relative=percentiles(
                np.sqrt((xx[mask]-2)**2+2*xy[mask]**2+(yy[mask]-2)**2)/np.sqrt(8)),
            fourth_moment_radial_ratio=percentiles(scalar4[mask]/((10/7)*delta**2)),
            graph_vs_full_ball_ic=relative(discrete[None, mask], full_ball[None, mask], volumes[mask])["pooled"],
            full_ball_vs_local_ic=relative(full_ball[None, mask], local[None, mask], volumes[mask])["pooled"],
            graph_vs_local_ic=relative(discrete[None, mask], local[None, mask], volumes[mask])["pooled"],
        )
    out["pairs_removed_by_visibility"] = int(np.sum(~data["visible"]))
    out["pairs_in_radial_support"] = len(data["pairs"])
    out["area"] = float(volumes.sum())
    out["analytic_area"] = float(np.pi*(np.prod(spec["geometry"]["axes"])-np.sum(holes[:, 2]**2)))
    return out


def invariants(data):
    mass, energy = data["mass"], data["energy"]
    return dict(mass=mass.tolist(), energy=energy.tolist(),
                mass_drift=float(np.max(abs(mass-mass[0]))),
                energy_max_increase=max(0., float(np.diff(energy).max())),
                energy_decrease=float(energy[0]-energy[-1]))


def analyze(args):
    root = args.study
    old_bank, fem_bank = (read_json(path / "manifest.json") for path in (args.native_bank, args.fem_bank))
    spec = old_bank["specification"]
    if (old_bank["status"] != "passed" or fem_bank["status"] != "passed"
            or spec != fem_bank["specification"]):
        raise ValueError("Both historically accepted reference specifications must match")
    fem_cases = {row["index"]: row for row in fem_bank["cases"] if row["status"] == "passed"}
    tags = args.tags
    if len(set(tags)) != len(tags):
        raise ValueError("Explicit distinct experiment tags required")
    results = {"source_banks": [str(args.native_bank), str(args.fem_bank)], "time": None,
               "specification": spec, "wall_band": BAND, "development": DEVELOPMENT,
               "held_out": HELD_OUT, "cases": {}}
    for index in args.indices:
        old_src = args.native_bank / old_bank["conditions"][index]["file"]
        old = read_fields(old_src, FIELDS)
        fem_src = args.fem_bank / fem_cases[index]["file"]
        fem = read_fields(fem_src, FIELDS)
        for key in ("holes", "points", "volumes", "time"):
            np.testing.assert_array_equal(old[key], fem[key])
        points, volumes, holes = (fem[key] for key in ("points", "volumes", "holes"))
        if results["time"] is not None:
            np.testing.assert_array_equal(results["time"], fem["time"])
        results["time"] = fem["time"].tolist()
        masks = regions(*clearances(points, holes, spec["geometry"]))
        # Independent verification of the closed-form radial normalization.
        np.testing.assert_allclose([240*quad(lambda r: r**n*(1-r)**2, 0, 1)[0]
                                   for n in (1, 3, 5)], [20, 4, 10/7])
        exact_initial = initial_field(points, ConfigDict(spec), xp=np)
        results["cases"][str(index)] = case = dict(
            sources={"baseline": str(old_src), "local_fem": str(fem_src)},
            source_hashes={"baseline": sha256(old_src), "local_fem": sha256(fem_src)},
            regions={name: {"nodes": int(mask.sum()),
                            "area_fraction": float(volumes[mask].sum()/volumes.sum())}
                     for name, mask in masks.items()},
            local_fem=dict(invariants=invariants(fem), manifest=fem_cases[index]),
            evaluations={}, sensitivity={},
        )
        projections, meshes = {}, {}
        for tag in ("baseline", *tags):
            if tag == "baseline":
                data, metadata = old, None
                src = old_src
            else:
                src = root / tag / str(index) / "fields.npz"
                metadata_path = src.with_name("run.json")
                if not metadata_path.exists():
                    continue
                data = read_fields(src, (*FIELDS, "pairs", "visible"))
                metadata = read_json(metadata_path)
                if metadata["specification"] != spec or metadata["index"] != index:
                    raise ValueError(f"Inconsistent experiment specification: {src}")
                for key in ("holes", "time"):
                    np.testing.assert_array_equal(data[key], fem[key])
            mesh_scale = spec["geometry"]["mesh_size"] if metadata is None else metadata["h"]
            if mesh_scale in meshes:
                for key, values in zip(("points", "volumes"), meshes[mesh_scale], strict=True):
                    np.testing.assert_array_equal(data[key], values,
                                                  err_msg=f"Case {index}, h={mesh_scale}, {tag}")
            else:
                meshes[mesh_scale] = data["points"], data["volumes"]
            operator = reconstruction(data["points"], points, holes)
            projected = {key: project(data[key], operator) for key in ("phi", "mu")}
            projections[tag] = projected
            cubic = reconstruction(data["points"], points, holes, order=3)
            alternative = {key: project(data[key], cubic) for key in ("phi", "mu")}
            evaluations = compare(projected, fem, volumes, masks)
            for name in masks:
                phase = evaluations[name]["phi"]
                phase["squared_error_share"] = phase["numerator"]/evaluations["all"]["phi"]["numerator"]
            case["evaluations"][tag] = dict(
                field_path=str(src), metadata=metadata, area=evaluations,
                equal_node=compare(projected, fem, np.ones_like(volumes), {"all": masks["all"]})["all"],
                invariants=invariants(data),
                transfer_reconstruction_spread=compare(alternative, projected, volumes, masks),
                transfer_phi0_relative={name: relative(projected["phi"][0:1, mask],
                    exact_initial[None, mask], volumes[mask])["pooled"] for name, mask in masks.items()},
            )
            if metadata is not None:
                case["evaluations"][tag]["quadrature"] = moments(data, spec, metadata["delta"], metadata["visibility"])
            if tag == "old_reintegration":
                for key in ("phi", "mu"):
                    np.testing.assert_allclose(data[key], old[key], atol=3e-8, rtol=1e-7)
        for comparison in args.pairs:
            tag_a, tag_b = comparison.split(":")
            if tag_a in projections and tag_b in projections:
                case["sensitivity"][comparison] = compare(projections[tag_a], projections[tag_b], volumes, masks)
    if args.selection is not None:
        results["acceptance"] = accept(results, read_json(args.selection))
    return results


def accept(results, selection):
    candidate, spatial, temporal = (selection[name] for name in ("candidate", "space", "time"))
    rows = []
    for index in (*DEVELOPMENT, *HELD_OUT):
        case = results["cases"][str(index)]
        evaluations = case["evaluations"]
        result = evaluations[candidate]
        params = result["metadata"]
        space, time = (evaluations[tag]["metadata"] for tag in (spatial, temporal))
        for key, value in selection["parameters"].items():
            if params[key] != value:
                raise ValueError(f"Candidate departs from its frozen {key}")
        for key in ("rtol", "max_step", "delta", "visibility"):
            if params[key] != space[key]:
                raise ValueError(f"Spatial sensitivity changes {key}")
        for key in ("h", "delta", "visibility"):
            if params[key] != time[key]:
                raise ValueError(f"Temporal sensitivity changes {key}")
        if not (space["h"] < params["h"] and time["rtol"] < params["rtol"]
                and time["max_step"] < params["max_step"]):
            raise ValueError("Acceptance runs require genuine refinement")
        baseline = evaluations["baseline"]["area"]["all"]["phi"]
        phase = result["area"]["all"]["phi"]
        denominators = phase["denominator"]
        improvement = baseline["pooled"] - phase["pooled"]
        space_sensitivity, time_sensitivity = (
            np.sqrt(case["sensitivity"][f"{candidate}:{tag}"]["all"]["phi"]["numerator"]/denominators)
            for tag in (spatial, temporal)
        )
        passed = improvement > space_sensitivity + time_sensitivity
        rows.append(dict(index=index, development=index in DEVELOPMENT, passed=bool(passed),
                         phase_baseline=baseline["pooled"], phase_candidate=phase["pooled"],
                         phase_improvement=improvement, space_sensitivity=float(space_sensitivity),
                         time_sensitivity=float(time_sensitivity),
                         improvement_over_sum=float(improvement/(space_sensitivity+time_sensitivity))))
    return dict(selection=selection, rows=rows, passed=all(row["passed"] for row in rows),
                gate="Whole-domain pooled phase improvement exceeds the sum of the two paired "
                     "refinement differences, all divided by the same local FEM norm.")


def write_results(results, output):
    with output.with_suffix(".json").open("x") as stream:
        stream.write(json.dumps(results, indent=2, allow_nan=False)+"\n")
    with output.with_suffix(".csv").open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["geometry", "setting", "phase_equal_node_pct", *[
            f"{field}_{region}_area_pct" for field in ("phi", "mu")
            for region in ("all", "inner", "wall", "outer_wall", "hole_wall")],
            "nodes", "mesh_plus_graph_assembly_seconds", "bdf_seconds", "elapsed_seconds", "peak_rss_mib"])
        for index, case in results["cases"].items():
            for tag, result in case["evaluations"].items():
                metadata = result["metadata"]
                writer.writerow([index, tag, 100*result["equal_node"]["phi"]["pooled"], *[
                    100*result["area"][region][field]["pooled"] for field in ("phi", "mu")
                    for region in ("all", "inner", "wall", "outer_wall", "hole_wall")],
                    *(["", "", "", "", ""] if metadata is None else [
                        metadata["points"], metadata["mesh_seconds"] + metadata["assembly_seconds"],
                        metadata["bdf_seconds"], metadata["elapsed_seconds"], metadata["process_peak_rss_mib"]])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-bank", type=Path, required=True)
    parser.add_argument("--fem-bank", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    parser.add_argument("--tags", nargs="*", required=True)
    parser.add_argument("--pairs", nargs="*", required=True, help="Run-tag pairs in a:b order")
    parser.add_argument("--selection", type=Path)
    arguments = parser.parse_args()
    write_results(analyze(arguments), arguments.output)
