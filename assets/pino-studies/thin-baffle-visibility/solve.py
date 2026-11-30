"""Four direct heat integrations for the published thin-baffle visibility control."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import expm_multiply
from scipy.spatial import cKDTree


H = 0.01
DELTA = 0.08
DIFFUSIVITY = 1.0
VOLUME = H**2
TIMES = np.linspace(0.0, 0.025, 51)


def candidate_graph():
    # Integer coordinates count half-cells. The fluid cells and their order
    # coincide with the original open-geometry direct integration.
    x, y = np.meshgrid(2*np.arange(100)+1, 2*np.arange(60)+1, indexing="ij")
    xmin, xmax, top, mid = 98, 102, 96, 100
    fluid = (x < xmin) | (x > xmax) | (y > top)
    integer_points = np.column_stack((x[fluid], y[fluid]))
    points = integer_points * (H/2)
    right = integer_points[:, 0] > mid
    np.testing.assert_allclose(len(points)*VOLUME, 0.6-0.02*0.48, rtol=0, atol=1e-14)

    radius = round(DELTA/H)
    pairs = cKDTree(integer_points).query_pairs(2*radius, output_type="ndarray")
    diff = integer_points[pairs[:, 1]] - integer_points[pairs[:, 0]]
    squared = np.einsum("ij,ij->i", diff, diff)
    positive_support = squared < (2*radius)**2
    i, j = pairs[positive_support].T
    distance = 0.5*H*np.sqrt(squared[positive_support])

    def coefficient(r):
        return (120/(np.pi*DELTA**4)) * np.maximum(0, 1-r/DELTA)**2 * VOLUME

    shifts = H*np.arange(-radius, radius+1)
    sx, sy = np.meshgrid(shifts, shifts)
    stencil = coefficient(np.hypot(sx, sy))
    calibration = 2 / np.sum(stencil*sx**2)
    moments = calibration*np.array([np.sum(stencil*sx**2), np.sum(stencil*sy**2),
                                    np.sum(stencil*sx*sy)])
    np.testing.assert_allclose(moments, [2, 2, 0], rtol=0, atol=1e-12)
    weight = DIFFUSIVITY*calibration*coefficient(distance)

    # Original segment test: entering the open interior of the rectangle
    # blocks the bond. Pure tangencies to the original tip remain admissible.
    x0, y0 = integer_points[i].T
    x1, y1 = integer_points[j].T
    dx, dy = x1-x0, y1-y0
    if np.any(i >= j) or np.any(dx < 0) or np.any(weight <= 0):
        raise ValueError("Expected unique index-ordered positive undirected bonds")
    possible = (x0 < xmax) & (x1 > xmin) & (dx > 0) & (np.minimum(y0, y1) < top)
    lowest_x = np.where(dy >= 0, np.maximum(x0, xmin), np.minimum(x1, xmax))
    open_blocked = possible & ((y0-top)*dx + dy*(lowest_x-x0) < 0)

    # Match the FEM's duplicated interface DOFs on the zero-width seam from
    # (0.5, 0.48) to (0.5, 0.60). No cell center lies on this interface.
    cross = right[i] != right[j]
    seam = cross & ((y0-top)*dx + dy*(mid-x0) >= 0)
    sealed_blocked = open_blocked | seam
    if np.any(cross & ~sealed_blocked) or np.any(right[i[cross]]):
        raise ValueError("The sealed cut must intercept every left-to-right crossing")

    px, py = points.T
    initial = np.where((px < 0.49) & (py < 0.36), 0.5*(1+np.cos(np.pi*py/0.36)), 0)
    volume = np.full(len(points), VOLUME)
    np.testing.assert_allclose(initial.sum()*VOLUME, 0.49*0.36/2, rtol=0, atol=1e-14)
    graph = dict(points=points, half_cell_points=integer_points, i=i, j=j, weight=weight,
                 open_blocked=open_blocked, sealed_blocked=sealed_blocked, seam=seam,
                 right=right, initial=initial, volume=volume)
    return graph, float(calibration), moments.tolist()


def weight_stats(weights):
    return dict(count=len(weights), coefficient_sum=float(weights.sum()),
                exchange_conductance_sum=float(VOLUME*weights.sum()),
                coefficient_min=float(weights.min()) if weights.size else None,
                coefficient_mean=float(weights.mean()) if weights.size else None,
                coefficient_max=float(weights.max()) if weights.size else None)


def integrate(graph, geometry, visibility, output):
    start = perf_counter()
    blocked = graph[f"{geometry}_blocked"]
    keep = ~blocked if visibility == "on" else np.ones_like(blocked)
    i, j = graph["i"][keep], graph["j"][keep]
    rate = graph["weight"][keep]
    right, initial = graph["right"], graph["initial"]
    n = len(initial)
    off = sparse.coo_matrix((np.tile(rate, 2), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    if (off-off.T).nnz or np.any(off.data <= 0):
        raise ValueError("Positive symmetric off-diagonal operator required")
    components = connected_components(off, directed=False, return_labels=False)
    if components != (2 if (geometry, visibility) == ("sealed", "on") else 1):
        raise ValueError(f"Unexpected number of connected components: {components}")
    row_sum = np.asarray(off.sum(axis=1)).ravel()
    op = off-sparse.diags(row_sum)
    constant_defect = float(np.max(np.abs(op @ np.ones(n))))
    conservation_defect = float(np.max(np.abs(op.T @ graph["volume"])))
    if constant_defect > 1e-8 or conservation_defect > 1e-12:
        raise ArithmeticError("Discrete graph fails constant preservation or conservation")

    # Each cut bond is oriented once, left i -> right j. Positive rate
    # means tracer enters the right half, for either path classification.
    cross = right[i] != right[j]

    def cut_row(path):
        selected = cross & path
        conductance = VOLUME*rate[selected]
        return (np.bincount(i[selected], weights=conductance, minlength=n)
                - np.bincount(j[selected], weights=conductance, minlength=n))

    cut = np.stack((cut_row(~blocked[keep]), cut_row(blocked[keep])))
    cut_residual = cut.sum(axis=0)-VOLUME*(op.T @ right.astype(float))
    np.testing.assert_allclose(cut_residual, 0, rtol=0, atol=1e-14)
    # The final two state entries integrate Q_opening(c), Q_solid(c)
    # with the same exponential propagation as the concentration.
    augmented = sparse.bmat([[op, None], [sparse.csr_matrix(cut), sparse.csr_matrix((2, 2))]],
                            format="csr")
    state0 = np.r_[initial, 0.0, 0.0]
    setup_done = perf_counter()
    solution = expm_multiply(augmented, state0, start=0.0, stop=TIMES[-1], num=len(TIMES),
                             traceA=op.diagonal().sum())
    solved = perf_counter()
    c, accumulated = solution[:, :n], solution[:, n:]
    flux = c @ cut.T
    m0 = initial.sum()*VOLUME
    total_mass = c.sum(axis=1)*VOLUME
    right_mass = c[:, right].sum(axis=1)*VOLUME
    drift = total_mass-m0
    balance = (right_mass-right_mass[0]-accumulated.sum(axis=1))*(100/m0)
    if (np.abs(balance).max() > 1e-9 or np.abs(drift/m0).max() > 1e-11 or
            c.min() < -1e-12 or c.max() > initial.max()+1e-12):
        raise ArithmeticError("Trajectory failed cut-balance, mass or concentration bounds")

    np.savez_compressed(output/f"fields-{geometry}-{visibility}.npz", time=TIMES,
                        concentration=c, right=right, opening_rate_row=cut[0], solid_rate_row=cut[1])
    records = []
    pct = 100/m0
    for k, t in enumerate(TIMES):
        records.append(dict(geometry=geometry, visibility=visibility, time=t, initial_total_mass=m0,
                            initial_right_mass=right_mass[0], total_mass=total_mass[k],
                            total_mass_drift=drift[k], total_mass_drift_relative=drift[k]/m0,
                            right_mass=right_mass[k], right_mass_pct=right_mass[k]*pct,
                            opening_rate=flux[k, 0], solid_rate=flux[k, 1],
                            opening_rate_pct_per_time=flux[k, 0]*pct,
                            solid_rate_pct_per_time=flux[k, 1]*pct,
                            opening_cumulative=accumulated[k, 0], solid_cumulative=accumulated[k, 1],
                            opening_cumulative_pct=accumulated[k, 0]*pct,
                            solid_cumulative_pct=accumulated[k, 1]*pct, balance_defect_pp=balance[k]))
    degrees = np.diff(off.indptr)
    stats = dict(geometry=geometry, visibility=visibility, nodes=n, bonds=len(i),
                 connected_components=components, min_degree=int(degrees.min()),
                 mean_degree=float(degrees.mean()), max_degree=int(degrees.max()),
                 active_opening_cut=weight_stats(rate[cross & ~blocked[keep]]),
                 active_solid_cut=weight_stats(rate[cross & blocked[keep]]),
                 max_constant_defect=constant_defect, max_volume_conservation_defect=conservation_defect,
                 max_cut_row_defect=float(np.max(np.abs(cut_residual))),
                 min_concentration=float(c.min()), max_concentration=float(c.max()),
                 max_abs_total_mass_drift_relative=float(np.max(np.abs(drift/m0))),
                 max_abs_balance_defect_pp=float(np.max(np.abs(balance))),
                 operator_setup_seconds=setup_done-start, expm_multiply_seconds=solved-setup_done)
    return records, stats


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    graph, calibration, moments = candidate_graph()
    graph_seconds = perf_counter()-start
    np.savez_compressed(output/"graph.npz", **graph)
    config = dict(format_version=1, h=H, delta=DELTA, diffusivity=DIFFUSIVITY, final_time=TIMES[-1],
                  output_times=TIMES.tolist(), particle_volume=VOLUME, domain=[0, 1, 0, 0.60],
                  baffle_rectangle=[0.49, 0.51, 0.0, 0.48], seal_segment=[[0.5, 0.48],[0.5, 0.60]],
                  right_cut_x=0.5, support="0 < r < delta, cell centres only",
                  kernel="scale * diffusivity * 120/(pi*delta^4) * max(0,1-r/delta)^2 * h^2",
                  scale=calibration, full_stencil_xx_yy_xy=moments,
                  initial="(1 + cos(pi*y/0.36))/2 if x < 0.49 and y < 0.36; 0 elsewhere",
                  initial_total_mass=graph["initial"].sum()*VOLUME,
                  time_integrator="scipy.sparse.linalg.expm_multiply with explicit trace on "
                                  "the concentration generator augmented by two cumulative-flux rows",
                  numpy=np.__version__, scipy=scipy.__version__,
                  wall_rule="Exact segment intersection with the open interior of the baffle. "
                            "The sealed case also blocks intersection with the closed seal segment.",
                  outer_walls="The convex box contains every bond segment. "
                              "No exterior particles, ghost fluxes or local renormalisation.",
                  particle_change_at_seal="Identical particle centres, volumes, candidate bonds and "
                                          "coefficients. Only the impermeable zero-width seam is added.",
                  rate_orientation="Positive into x>0.5. Each unordered crossing counted once.",
                  unit_pct="100 times the mass (or rate) divided by initial total mass",
                  weight_units="coefficient has inverse-time units. Exchange conductance equals "
                               "particle volume times coefficient.")
    save_json(output/"config.json", config)
    i, j = graph["i"], graph["j"]
    cross = graph["right"][i] != graph["right"][j]
    stats = dict(candidate_bonds=weight_stats(graph["weight"]),
                 candidate_cut=weight_stats(graph["weight"][cross]), geometry={}, cases=[],
                 graph_build_seconds=graph_seconds)
    records = []
    for geometry in ("open", "sealed"):
        blocked = graph[f"{geometry}_blocked"]
        stats["geometry"][geometry] = dict(
            restored_by_removing_filter=weight_stats(graph["weight"][blocked]),
            restored_cut=weight_stats(graph["weight"][blocked & cross]),
            restored_same_side=weight_stats(graph["weight"][blocked & ~cross]),
            visible_cut=weight_stats(graph["weight"][~blocked & cross]))
        for visibility in ("on", "off"):
            case_rows, case_stats = integrate(graph, geometry, visibility, output)
            records.extend(case_rows)
            stats["cases"].append(case_stats)
            print(f"{geometry} {visibility} right {case_rows[-1]['right_mass_pct']:.10g}% "
                  f"after {case_stats['expm_multiply_seconds']:.3f} s", flush=True)
    with (output/"mass_exchange.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    stats["elapsed_seconds"] = perf_counter()-start
    save_json(output/"graph_stats.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
