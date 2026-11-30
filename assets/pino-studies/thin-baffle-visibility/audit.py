"""Independent geometry, exchange and timestep audit of the insulating baffle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


H = 0.01
DELTA = 0.08
MASS = 0.49 * 0.36 / 2
TIMES = np.linspace(0, 0.025, 51)
THRESHOLD_PCT = 0.1
OBSERVABLES = ("right_mass_pct", "opening_cumulative_pct", "solid_cumulative_pct")


def check(error, limit, description):
    value = float(np.max(np.abs(error)))
    if not np.isfinite(value) or value > limit:
        raise ArithmeticError(f"{description}: {value} exceeds {limit}")
    return value


def audit_candidates(g):
    xy = g["half_cell_points"]
    i, j = g["i"], g["j"]
    points = g["points"]
    np.testing.assert_array_equal(points, xy * (H / 2))
    x, y = xy.T
    occupied = set(zip(x.tolist(), y.tolist()))
    expected = {(a,b) for a in range(1,200,2) for b in range(1,120,2)
                if a < 98 or a > 102 or b > 96}
    if occupied != expected or len(xy) != len(expected) or not np.all(i < j):
        raise ValueError("Unexpected physical points, material partition, or edge ordering")
    np.testing.assert_array_equal(g["right"], x > 100)
    np.testing.assert_array_equal(g["volume"], np.full(len(xy), H**2))
    initial = np.where((x < 98) & (y < 72), (1 + np.cos(np.pi * y * (H / 2) / 0.36)) / 2, 0)
    check(g["initial"] - initial, 5e-16, "initial concentration")

    # Enumerate the half-stencil on an integer address grid (independent of a radius search).
    index = np.full((100,60), -1)
    index[x // 2,y // 2] = np.arange(len(x))
    codes = []
    moment = 0.0
    for dx in range(8):
        for dy in range(-7,8):
            squared = dx**2 + dy**2
            if squared >= 64 or (dx == 0 and dy <= 0):
                continue
            moment += 2 * (dx * H)**2 * (1 - np.sqrt(squared) / 8)**2
            ax = x // 2 + dx
            ay = y // 2 + dy
            valid = (ax < 100) & (ay >= 0) & (ay < 60)
            target = index[ax[valid],ay[valid]]
            start = np.flatnonzero(valid)[target >= 0]
            codes.append(start * len(x) + target[target >= 0])
    np.testing.assert_array_equal(np.sort(i * np.int64(len(x)) + j), np.sort(np.concatenate(codes)))
    lengths = np.hypot(*(xy[i] - xy[j]).T) * (H / 2)
    weights = (2 / moment) * (1 - lengths / DELTA)**2
    weight_defect = check(g["weight"] - weights, 1e-12, "stencil moment calibrated coefficients")

    # Clip only the portion below the cap in y, then check its x range against the
    # open solid. Cross-products keep tangencies exactly distinguishable.
    low = np.where(y[i] <= y[j], i, j)
    high = np.where(y[i] <= y[j], j, i)
    below = (y[high] <= 96) & (np.minimum(x[i],x[j]) < 102) & (np.maximum(x[i],x[j]) > 98)
    partial = (y[low] < 96) & (y[high] > 96)
    dy = y[high] - y[low]
    at_low = x[low] * dy
    at_cap = at_low + (x[high] - x[low]) * (96 - y[low])
    open_block = below | (partial & (np.minimum(at_low,at_cap) < 102*dy) &
                          (np.maximum(at_low,at_cap) > 98*dy))
    cross = g["right"][i] != g["right"][j]
    cap_or_higher = (y[i]-96)*(x[j]-x[i]) + (y[j]-y[i])*(100-x[i]) >= 0
    sealed_block = open_block | (cross & cap_or_higher)
    for geometry, blocked in (("open", open_block), ("sealed", sealed_block)):
        np.testing.assert_array_equal(g[f"{geometry}_blocked"], blocked)
    if np.any(cross & ~sealed_block):
        raise AssertionError("Sealed cut retains a visible edge")
    return {"material_points": len(x), "unique_positive_candidate_pairs": len(i),
            "weight_max_abs_difference": weight_defect,
            "open_solid_pairs": int(open_block.sum()), "sealed_solid_pairs": int(sealed_block.sum()),
            "open_cut_solid_pairs": int(np.count_nonzero(open_block & cross)),
            "open_cut_visible_pairs": int(np.count_nonzero(~open_block & cross))}


def heun(g, kept, paths, nsub):
    i, j, w = (g[key][kept] for key in ("i", "j", "weight"))
    n = len(g["initial"])
    adjacency = sparse.csr_matrix((w, (i,j)), shape=(n,n))
    adjacency = adjacency + adjacency.T
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    laplace = adjacency - sparse.diags(degree)
    dt = TIMES[1] / nsub
    if degree.max() * dt >= 1:
        raise ValueError("RK2 step exceeds the positivity bound")
    path_rows = np.stack([np.bincount(a, weights=mass_weights, minlength=n) -
                          np.bincount(b, weights=mass_weights, minlength=n)
                          for a,b,mass_weights in paths])
    c = g["initial"].copy()
    exchange = np.zeros(2)
    trace = np.zeros(((len(TIMES)-1)*nsub + 1,3))
    trace[0,0] = 100 * (c[g["right"]] @ g["volume"][g["right"]]) / MASS
    for k in range(1,len(trace)):
        predictor = c + dt * (laplace @ c)
        exchange += (dt/2) * (path_rows @ (c + predictor))
        c = (c + predictor + dt*(laplace @ predictor)) / 2
        trace[k,0] = 100 * (c[g["right"]] @ g["volume"][g["right"]]) / MASS
        trace[k,1:] = (100/MASS) * exchange
    check(trace[:,0] - trace[0,0] - trace[:,1:].sum(axis=1), 5e-11, "RK2 integrated paths")
    return trace


def crossings(times, trace):
    """First threshold exceedance with a bracket and linear interpolation in time."""
    out = {}
    for name, curve in zip(OBSERVABLES,trace.T):
        above = np.flatnonzero(curve >= THRESHOLD_PCT)
        if not len(above):
            out[name] = None
            continue
        k = int(above[0])
        if k == 0:
            raise ValueError("Threshold already attained at initial time")
        t = np.interp(THRESHOLD_PCT, curve[k-1:k+1], times[k-1:k+1])
        out[name] = {"time": float(t), "bracket": times[k-1:k+1].tolist()}
    return out


def audit_case(g, out, geo, vis, records, refinement):
    with np.load(out / f"fields-{geo}-{vis}.npz") as f:
        c, t = f["concentration"], f["time"]
        np.testing.assert_array_equal(t, TIMES)
        np.testing.assert_array_equal(f["right"], g["right"])
    np.testing.assert_array_equal(c[0], g["initial"])
    rows = [r for r in records if (r["geometry"], r["visibility"]) == (geo,vis)]
    def column(name):
        return np.array([float(row[name]) for row in rows])
    np.testing.assert_array_equal(column("time"), TIMES)
    right = g["right"]
    i, j = g["i"], g["j"]
    blocked = g[f"{geo}_blocked"]
    kept = ~blocked if vis == "on" else np.ones_like(blocked)
    cross = right[i] != right[j]
    if np.any(right[i[cross]]):
        raise ValueError("Cut edge orientation is inconsistent")
    n = len(right)
    adj = sparse.coo_matrix((np.ones(kept.sum(), dtype=bool), (i[kept],j[kept])), shape=(n,n))
    components = connected_components(adj, directed=False, return_labels=False)
    if components != (2 if (geo,vis)==("sealed","on") else 1):
        raise ValueError("Incorrect number of connected components")
    volume = g["volume"]
    right_pct = (100/MASS) * (c[:,right] @ volume[right])
    total = c @ volume
    if np.min(c) < -1e-12 or np.max(c) > g["initial"].max()+1e-12:
        raise ArithmeticError("Concentration maximum principle violated")
    result = dict(components=int(components),
                  right_inventory_max_defect_pp=check(right_pct-column("right_mass_pct"), 5e-11, "right mass"),
                  total_mass_max_relative_drift=check((total - MASS)/MASS, 1e-11, "total mass"))
    paths = []
    for name, mask in (("opening",~blocked), ("solid",blocked)):
        selected = kept & cross & mask
        a, b = i[selected], j[selected]
        mass_weights = g["weight"][selected] * volume[a]
        paths.append((a,b,mass_weights))
        rate = np.array([np.sum((state[a]-state[b]) * mass_weights) for state in c])
        result[f"{name}_rate_max_defect_pct_per_time"] = check(
            (100/MASS)*rate - column(f"{name}_rate_pct_per_time"), 1e-9, f"{name} edge rates")
        if not len(a):
            np.testing.assert_array_equal(column(f"{name}_cumulative_pct"), 0.0)
    exact = np.column_stack([column(field) for field in OBSERVABLES])
    result["accumulation_max_defect_pp"] = check(right_pct - right_pct[0] - exact[:,1:].sum(axis=1),
                                                  5e-11, "integrated signed exchange")
    if geo == "open":
        traces = []
        result["time_resolution"] = {"exponential_51_crossings": crossings(TIMES,exact)}
        for nsub in (8,16):
            trace = heun(g, kept, paths, nsub)
            traces.append(trace)
            saved = trace[::nsub]
            dt = TIMES[1]/nsub
            time = np.arange(len(trace))*dt
            difference = np.abs(saved - exact)
            result["time_resolution"][f"rk2_{nsub}_substeps_per_output"] = {
                "dt":dt, "steps":len(trace)-1, "threshold_crossings":crossings(time,trace),
                "max_abs_diff_vs_exponential_pp":dict(zip(OBSERVABLES, difference.max(axis=0).tolist()))}
            for time_k, values, errors in zip(TIMES,saved,difference):
                refinement.append([geo,vis,dt,time_k,*values,*errors])
        sensitivity = np.max(np.abs(traces[0][::8] - traces[1][::16]), axis=0)
        result["time_resolution"]["step_halving_max_abs_diff_pp"] = dict(zip(OBSERVABLES,sensitivity.tolist()))
        check(traces[1][::16] - exact, 0.002, "refined RK2 transport")
    return result, c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory containing solve.py outputs")
    parser.add_argument("--archived-fields", type=Path, help="optional original h010-d080.npz")
    parser.add_argument("--archived-fem", type=Path, help="optional original fitted fem-opening.json")
    args = parser.parse_args()
    out = args.output
    with np.load(out / "graph.npz") as data:
        g = {k:data[k] for k in data.files}
    with (out / "mass_exchange.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != 4*len(TIMES):
        raise ValueError("Expected four complete trajectories")
    receipt = {"candidate_graph":audit_candidates(g), "arrival_threshold_pct":THRESHOLD_PCT, "cases":{}}
    refinement = []
    for geo in ("open","sealed"):
        for vis in ("on","off"):
            result, fields = audit_case(g,out,geo,vis,records,refinement)
            receipt["cases"][f"{geo}_{vis}"] = result
            if (geo,vis) == ("open","on") and args.archived_fields:
                with np.load(args.archived_fields) as original:
                    np.testing.assert_array_equal(original["points"], g["points"])
                    np.testing.assert_array_equal(original["time"], TIMES)
                    np.testing.assert_allclose([original["h"], original["horizon"]], [H,DELTA], rtol=0, atol=0)
                    archived_diff = check(fields-original["concentration"], 1e-12, "archived open visible field")
                receipt["original_nonlocal_field"] = {
                    "name":args.archived_fields.name,"sha256":hashlib.sha256(args.archived_fields.read_bytes()).hexdigest(),
                    "all_51_by_5904_max_abs_concentration_difference":archived_diff}
            if (geo,vis) == ("open","off"):
                open_off = fields
            if (geo,vis) == ("sealed","off"):
                result["open_vs_sealed_radius_only_field_defect"] = check(fields-open_off, 1e-12, "radius-only pair")
    if args.archived_fem:
        original = json.loads(args.archived_fem.read_text())
        fem = np.genfromtxt(out/"reference.csv", delimiter=",", names=True)
        np.testing.assert_array_equal(fem["time"],original["time"])
        receipt["original_fem_mass"] = {"name":args.archived_fem.name,
            "sha256":hashlib.sha256(args.archived_fem.read_bytes()).hexdigest()}
        for geo, saved_name in (("open","opened"),("sealed","sealed")):
            error = fem[f"{geo}_fem_pct"] - (100/MASS)*np.array(original[saved_name]["right_mass"])
            receipt["original_fem_mass"][f"{geo}_51_snapshots_max_defect_pp"] = check(error, 1e-11,"FEM mass")
    with (out/"time_refinement.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["geometry","visibility","rk2_dt","time",*OBSERVABLES,
                         *(f"{name}_absolute_diff_vs_expm_pp" for name in OBSERVABLES)])
        writer.writerows(refinement)
    (out / "audit.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
