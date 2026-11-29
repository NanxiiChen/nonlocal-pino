"""Verify the full compact graph and frozen spatial-only JVP comparison."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from docs.tasks.spinodal_direct_analysis import (
    BAND, DEVELOPMENT, FIELDS, HELD_OUT, clearances, compare, invariants,
    percentiles, project, reconstruction, regions, relative,
)
from docs.tasks.spinodal_direct_solve import graph, max_abs, read_fields, read_json, sha256


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def compact_graph(data, run, bank):
    points, volumes, holes = (data[key] for key in ("points", "volumes", "holes"))
    A, pairs, visible = graph(points, volumes, holes, run["delta"], True)
    A = A * run["scale"]
    for key in ("points", "volumes", "holes"):
        np.testing.assert_array_equal(data[key], bank[key])
    indices = np.broadcast_to(np.arange(len(points))[:, None], bank["neighbors"].shape)
    off = sparse.csr_matrix((bank["coefficients"].ravel(),
                            (indices.ravel(), bank["neighbors"].ravel())), shape=A.shape)
    np.testing.assert_allclose((A - sparse.diags(A.diagonal()) + off).data, 0, atol=2e-10)
    if sparse.csgraph.connected_components(A, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected compact graph")
    weighted = sparse.diags(volumes) @ A
    checks = dict(exchange=max_abs((weighted-weighted.T).data), constants=max_abs(np.asarray(A.sum(axis=1))),
                  conservation=max_abs(A.T@volumes))
    np.testing.assert_array_less(list(checks.values()), [1e-11, 1e-8, 1e-10])

    delta = run["delta"]
    z = points[bank["neighbors"]] - points[:, None]
    coefficients = bank["coefficients"]
    nearest = cKDTree(points).query(points, k=2)[0][:, 1]
    degree = np.count_nonzero(coefficients, axis=1)
    moments = dict(
        nearest_center=nearest, neighbors=degree,
        m0_offdiag_ratio=coefficients.sum(axis=1)*delta**2/20,
        m1_delta_scaled=np.linalg.norm(np.einsum("ij,ijk->ik", coefficients, z), axis=1)*delta,
        m2_trace_over_4=np.einsum("ij,ijk,ijk->i", coefficients, z, z)/4,
        m4_radial_ratio=np.sum(coefficients*np.sum(z*z, axis=-1)**2, axis=1)/((10/7)*delta**2),
    )
    outer, hole = clearances(points, holes, run["specification"]["geometry"])
    clearance = np.minimum(outer, hole)
    masks = regions(outer, hole)
    masks.update(full_horizon_interior=clearance > delta, truncated_horizon=clearance <= delta)
    return dict(invariants=checks, undirected_pairs=int(degree.sum()//2),
                pairs_removed_by_visibility=int(np.count_nonzero(~visible)), radial_pairs=len(pairs),
                distributions={region:{key:percentiles(values[mask]) for key,values in moments.items()}
                               for region,mask in masks.items()})


def transfer(native, fem):
    for key in ("time", "holes"):
        np.testing.assert_array_equal(native[key], fem[key])
    operator = reconstruction(native["points"], fem["points"], fem["holes"])
    return {key:project(native[key], operator) for key in ("phi", "mu")}


def audit_direct(study, prior):
    history = read_json(prior)
    status = study/"compact-refinements-status"
    if status.read_text().strip() != "0":
        raise ValueError("Compact grid and time refinements must pass before scoring")
    cases = {}
    for index in sorted((*DEVELOPMENT, *HELD_OUT)):
        old = history["cases"][str(index)]
        fem_path = Path(old["sources"]["local_fem"])
        fem = read_fields(fem_path, FIELDS)
        native_dir = study/"compact-full"/str(index)
        field_path = native_dir/"fields.npz"
        native, run = read_fields(field_path, FIELDS), read_json(native_dir/"run.json")
        if run["specification"] != history["specification"] or run["index"] != index:
            raise ValueError(f"Case {index} has inconsistent physical inputs")
        masks = regions(*clearances(fem["points"], fem["holes"], run["specification"]["geometry"]))
        measures = np.ones(len(fem["points"]))
        estimate = transfer(native, fem)
        bank = read_fields(study/"input-cartesian"/f"case-{index}.npz",
                           ("points", "volumes", "holes", "neighbors", "coefficients"))
        baseline = old["evaluations"]["baseline"]["equal_node"]["phi"]["pooled"]
        intermediate = old["evaluations"]["d040_h014"]["equal_node"]["phi"]["pooled"]
        compact = compare(estimate, fem, measures, masks)["all"]
        physics = invariants(native)
        if max(physics["mass_drift"], physics["energy_max_increase"]) >= 1e-9:
            raise ValueError(f"Direct compact trajectory fails invariants in {index}")
        row = dict(index=index, baseline_phi=baseline, intermediate_phi=intermediate, compact_equal_node=compact,
                   compact_area=compare(estimate, fem, fem["volumes"], masks),
                   improvement=baseline-compact["phi"]["pooled"], graph=compact_graph(native, run, bank),
                   physics=physics, run=run, field_path=str(field_path),
                   fem_path=str(fem_path), fem_sha256=sha256(fem_path))
        if index in HELD_OUT:
            fine_root = study/"full"/str(index)
            fine_run = read_json(fine_root/"run.json")
            if (fine_run["delta"], fine_run["spacing"]) != (.008, .005) or fine_run["specification"] != run["specification"]:
                raise ValueError(f"Unexpected fine direct graph in {index}")
            fine = read_fields(fine_root/"fields.npz", FIELDS)
            estimate_fine = transfer(fine, fem)
            row["fine"] = dict(run=fine_run, physics=invariants(fine),
                               equal_node=compare(estimate_fine, fem, measures, masks)["all"])
        row["refinements"] = {}
        for control in ("time", "spatial"):
            refined = study/f"compact-{control}"/str(index)
            more = read_fields(refined/"fields.npz", FIELDS)
            configuration = read_json(refined/"run.json")
            if configuration["delta"] != run["delta"]:
                raise ValueError(f"Changed horizon in {control} refinement {index}")
            if control == "time":
                for key in ("points", "volumes"):
                    np.testing.assert_array_equal(native[key], more[key])
            other = transfer(more, fem)
            common = {
                key:float(np.linalg.norm(estimate[key][start:]-other[key][start:]) /
                          np.linalg.norm(fem[key][start:]))
                for key,start in (("phi",0), ("mu",1))
            }
            row["refinements"][control] = dict(
                fem_scaled_sensitivity=common, run=configuration,
                direct_to_fem=compare(other, fem, measures, masks)["all"], physics=invariants(more),
            )
        sensitivity = sum(r["fem_scaled_sensitivity"]["phi"] for r in row["refinements"].values())
        if row["improvement"] <= sensitivity:
            raise ValueError(f"Compact direct improvement is below sensitivity in {index}")
        cases[str(index)] = row
    return dict(status="passed", prior=str(prior), held_out=HELD_OUT, development=DEVELOPMENT,
                time=history["time"], wall_band=BAND, cases=cases)


def follow_up_plan(path, study, first_plan):
    receipt = read_json(path)
    plan, = receipt["plans"]
    if (receipt["heldout"] != list(HELD_OUT) or plan["output"] != "fem-long-cartesian"
            or not (study/"jvp-long-fem-complete").is_file()):
        raise ValueError("Follow-up requires a separate frozen benchmark receipt")
    run = Path(plan["run"])
    earlier = Path(first_plan["run"])
    config = read_json(run/"config.json")
    base_config = read_json(earlier/"config.json")
    shared = ("bank", "graph", "derivative", "loss_metric", "original_batch", "original_times",
              "microbatch", "physical", "config_source", "geometry_pool", "count")
    for key in shared:
        if config[key] != base_config[key]:
            raise ValueError(f"Follow-up changed {key}")
    if (config["start_step"] != 56000 or config["steps"] != 12000 or config["training_labels"]
            or config["fem_fields_read"] or config["source_model_hash"] != sha256(earlier/"model-final.eqx")
            or config["source_optimizer_hash"] != sha256(earlier/"optimizer-final.eqx")):
        raise ValueError("Follow-up must continue the exact pure JVP model and optimizer state")
    history = [json.loads(line) for line in (run/"history.jsonl").read_text().splitlines()]
    best = min(history, key=lambda row:row["native_mean"])
    if (list(range(56000,68001,1000)) != [row["step"] for row in history]
            or any(set(row["native"]) != {str(i) for i in DEVELOPMENT} for row in history)
            or best["step"] != plan["step"]):
        raise ValueError("Follow-up selection differs from the recorded native-only schedule")
    return plan


def audit_input_pair(study):
    historical = study/"input-historical"
    compact = study/"input-cartesian"
    old, new = (read_json(root/"manifest.json") for root in (historical,compact))
    shared = ("source", "specification", "config_source", "train", "eval", "training_fields")
    if (any(old[k] != new[k] for k in shared) or old["evolved_fields_read"] or new["evolved_fields_read"]
            or old["train"] != list(range(1024)) or old["eval"] != sorted((*DEVELOPMENT,*HELD_OUT))):
        raise ValueError("Paired banks must share the original physical inputs and IDs")
    keys = ("holes", "condition", "condition_weights")
    for a,b,index in zip(old["records"],new["records"],old["train"]+old["eval"],strict=True):
        if (a["index"],b["index"]) != (index,index) or a["source"] != b["source"]:
            raise ValueError(f"Paired bank source IDs differ at {index}")
        first,second = read_fields(historical/a["file"],keys),read_fields(compact/b["file"],keys)
        for key in keys:
            np.testing.assert_array_equal(first[key],second[key])
    return dict(identical_geometry_features=len(old["records"]), graph=new["graph"],
                compact_nodes=[min(r["nodes"] for r in new["records"]),max(r["nodes"] for r in new["records"])],
                maximum_degree=max(r["degree"] for r in new["records"]))


def audit_final(study, direct, follow_up=None):
    freeze_path = study/"fem-freeze.json"
    freeze = read_json(freeze_path)
    pair_path = study/"jvp-paired-audit.json"
    pair = read_json(pair_path)
    if (pair["status"] != "passed" or not pair["identical_draws"] or not pair["identical_initial_state"]
            or pair["paired_updates"] != 2000 or freeze["heldout"] != list(HELD_OUT)):
        raise ValueError("The comparison requires paired training and the original six held-out IDs")
    sources = {i:direct["cases"][str(i)] for i in HELD_OUT}
    cases = {i:dict(index=i, old_direct=r["baseline_phi"], intermediate_direct=r["intermediate_phi"],
                    compact_direct=r["compact_equal_node"]["phi"]["pooled"],
                    fine_direct=r["fine"]["equal_node"]["phi"]["pooled"]) for i,r in sources.items()}
    plans = list(freeze["plans"])
    if follow_up is not None:
        first = next(plan for plan in plans if plan["output"] == "fem-selected-cartesian")
        plans.append(follow_up_plan(follow_up, study, first))
    runs = {}
    for plan in plans:
        label = plan["output"].removeprefix("fem-")
        path = study/plan["output"]/"report.json"
        report = read_json(path)
        digest = sha256(Path(plan["checkpoint"]))
        if (report["checkpoint_sha256"] != digest or plan["checkpoint_sha256"] != digest
                or report["status"] != "passed" or report["indices"] != list(HELD_OUT)
                or [r["index"] for r in report["rows"]] != list(HELD_OUT)):
            raise ValueError(f"Frozen checkpoint or geometry receipt mismatch in {label}")
        for row in report["rows"]:
            index = row["index"]
            prediction = read_fields(path.parent/f"prediction-{index}.npz",
                                     ("phi", "fem", "points", "holes", "time", "volumes"))
            reference = read_fields(Path(sources[index]["fem_path"]), ("phi", "points", "holes", "time", "volumes"))
            for key in ("points", "holes", "time", "volumes"):
                np.testing.assert_array_equal(prediction[key], reference[key])
            np.testing.assert_array_equal(prediction["fem"], reference["phi"])
            error = relative(prediction["phi"], reference["phi"], np.ones(len(reference["points"])))
            np.testing.assert_allclose(row["fem"]["by_time"], error["by_time"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(row["fem"]["pooled"], error["pooled"], rtol=0, atol=1e-12)
            reference_key = "old_direct" if label == "matched-historical" else "compact_direct"
            np.testing.assert_allclose(row["direct_to_fem"]["pooled"], cases[index][reference_key], rtol=0, atol=1e-12)
            cases[index][label] = error["pooled"]
        training = read_json(Path(plan["run"])/"summary.json")
        runs[label] = dict(report=str(path), checkpoint=plan["checkpoint"], sha256=digest,
                           step=plan["step"], device=report["device"], training=training,
                           max_mass_drift=max(r["mass_drift"] for r in report["rows"]),
                           max_saved_energy_increase=max(r["energy_max_increase"] for r in report["rows"]),
                           warm_query_seconds=mean(r["warm_query_seconds"] for r in report["rows"]))
    if "selected-cartesian" not in runs:
        runs["selected-cartesian"] = runs["matched-cartesian"]
        for case in cases.values():
            case["selected-cartesian"] = case["matched-cartesian"]
    summaries = {}
    for key in next(iter(cases.values())):
        if key != "index":
            values = [case[key] for case in cases.values()]
            summaries[key] = dict(mean=mean(values), worst=max(values), below_five=sum(v < .05 for v in values))
    inputs = audit_input_pair(study)
    return dict(status="passed", metric="Per-case equal-node pooled relative L2 of phase across 5 physical times",
                held_out=HELD_OUT, development=DEVELOPMENT, compact_graph=dict(delta=.016, spacing=.012),
                matched_inputs=inputs,
                direct_audit=str(study/"compact-audit.json"), paired_receipt=str(pair_path),
                frozen_checkpoints=str(freeze_path), follow_up_freeze=str(follow_up) if follow_up else None,
                cases=list(cases.values()), summaries=summaries, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--follow-up-freeze", type=Path)
    options = parser.parse_args()
    direct = audit_direct(options.study, options.prior)
    write(options.study/"compact-audit.json", direct)
    if options.result:
        write(options.result, audit_final(options.study, direct, options.follow_up_freeze))
