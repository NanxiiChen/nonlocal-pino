"""Audit the matched positive-time particle-wall flux on every original Ceramic test ID."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from docs.tasks.paper_ceramic_wall import DISTANCES, METHODS, layout, operators


def read(path):
    return Path(path).read_text(encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def field_checks(case, paths, config, wall_file, pooled):
    with np.load(paths[0]) as f:
        mesh = {k: f[k] for k in ("points", "triangles")}
        times, physical, reference = f["times"], f["physical_time"], f["fields"]
    np.testing.assert_allclose(physical, np.arange(11)*35, rtol=0, atol=1e-12)
    with np.load(wall_file) as data:
        np.testing.assert_array_equal(physical[1:], data["times_s"])
        np.testing.assert_array_equal(data["method_names"], METHODS)
        np.testing.assert_array_equal(data["observables"], ["flux_um_per_s", "dphi_per_um"])
        np.testing.assert_allclose(data["distances_um"], [0.3, 0.4, 0.5], atol=1e-14, rtol=0)
        coords, normals, weights, tags, arc = layout(case["geometry"], config)
        np.testing.assert_array_equal(tags, data["segment_index"])
        np.testing.assert_allclose(coords, data["wall_xy_star"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(normals, data["outward_normals"], atol=1e-14, rtol=0)
        particle = tags < 6
        weights_um = weights[particle] * config["nondim"]["L_c"] * 1e6
        np.testing.assert_allclose(weights_um, data["weights_um"][particle], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(np.bincount(tags[particle]), np.full(6, 256))
        if np.any(weights_um <= 0):
            raise ValueError("Nonpositive particle arclength weights")
        archived_flux = data["values"][:, :, :, particle, 0]
    # The original operator locates each inward ray sample inside a fitted
    # material triangle and checks its barycentric coordinates.
    stencils = operators(mesh, (coords, normals, weights, tags, arc))
    affine_defect = 0.0
    for d, matrices in list(stencils.items()):
        wall, inward1, inward2 = (mat[particle] for mat in matrices)
        coeff = (3*wall-4*inward1+inward2)/(2*d)
        affine_defect = max(affine_defect, float(np.max(np.abs(coeff@mesh["points"]-normals[particle]))))
        np.testing.assert_allclose(coeff@np.ones(len(mesh["points"])), 0, rtol=0, atol=1e-9)
        stencils[d] = (coeff, wall)
    if affine_defect > 1e-9:
        raise ValueError(f"Affine normal reproduction failed: {affine_defect}")
    physical_cfg = config["physical"]
    to_flux = -1e6 * physical_cfg["D"]/config["nondim"]["L_c"]
    max_flux_defect = 0.0
    rows = {}
    for i, method in enumerate(METHODS):
        if i == 0:
            fields = reference
        else:
            with np.load(paths[i]) as pred:
                np.testing.assert_array_equal(mesh["points"], pred["points"])
                np.testing.assert_array_equal(times, pred["times"])
                fields = pred["prediction"]
        phi, c = np.moveaxis(fields.astype(np.float64), -1, 0)
        q = c-(physical_cfg["c_se"]-physical_cfg["c_le"])*phi**2*(3-2*phi)-physical_cfg["c_le"]
        levels = []
        for k, d in enumerate(DISTANCES):
            calculated = (stencils[d][0] @ q[1:].T).T * to_flux
            if not np.isfinite(calculated).all():
                raise ValueError(f"{method} nonfinite flux")
            defect = np.max(np.abs(calculated-archived_flux[i, k]))
            max_flux_defect = max(max_flux_defect, float(defect))
            np.testing.assert_allclose(calculated, archived_flux[i, k], atol=2e-10, rtol=1e-12)
            levels.append(float(np.sqrt(np.mean(calculated**2, axis=0) @ weights_um / weights_um.sum())))
        # Validate the primary per-case aggregation against the independent
        # archived table, including all saved positive times and all particles.
        np.testing.assert_allclose(levels[1], pooled[(case["index"], method)], rtol=1e-10, atol=1e-12)
        field_at_wall = (stencils[DISTANCES[1]][1] @ phi.T).T
        contact = [bool((field_at_wall[:, tags[particle] == g] <= 0.5).any()) for g in range(6)]
        rows[method] = dict(flux_rms_um_per_s=levels[1], flux_rms_d03=levels[0], flux_rms_d05=levels[2],
                            particles_reached_at_saved_times=sum(contact))
    return rows, affine_defect, max_flux_defect


def run(manifest, wall_archive, output):
    source = json.loads(read(manifest))
    receipt = json.loads(read(wall_archive / "full/receipt.json"))
    arms = {a["key"]: a for a in source["arms"]}
    if set(arms) != set(METHODS[1:]) or source["checkpoint_step"] != 20000:
        raise ValueError("Expected the three original final-20k checkpoints")
    for arm in receipt["arms"]:
        original = arms[arm["key"]]
        if (Path(arm["evaluation"]) != Path(original["evaluation"]) or
                arm["checkpoint"] != original["checkpoint"] or sha(arm["checkpoint"]) != arm["checkpoint_sha256"]):
            raise ValueError(f'Checkpoint or evaluation mismatch for {arm["key"]}')
    ref_file = Path(receipt["reference_manifest"])
    if sha(ref_file) != receipt["reference_manifest_sha256"]:
        raise ValueError("Source FEM manifest hash mismatch")
    ref = json.loads(read(ref_file))
    cases = {r["index"]: r for r in ref["cases"]}
    inputs = {r["case"]: r for r in receipt["inputs"]}
    if sorted(cases) != list(range(64)) or len(ref["cases"]) != 64:
        raise ValueError("Expected all 64 reference test IDs")
    with (wall_archive / "summary/geometry_pooled.csv").open() as f:
        pooled = {(int(r["case"]), r["method"]): float(r["rms_flux_um_s"]) for r in csv.DictReader(f)
                  if r["segment"] == "particles" and float(r["distance_um"]) == 0.4}
    results, status = [], []
    for test_id, case in sorted(cases.items()):
        checked, reason, affine, pointwise = {}, "", None, None
        paths = [ref_file.parent / case["file"], *(
            Path(arms[k]["evaluation"]).parent / f"prediction_{test_id:03d}.npz" for k in METHODS[1:])]
        try:
            for path, signed in zip(paths, inputs[test_id]["inputs"], strict=True):
                if Path(signed["path"]) != path or sha(path) != signed["sha256"]:
                    raise ValueError(f"Field provenance mismatch at {path}")
            checked, affine, pointwise = field_checks(
                case, paths, ref["config"], wall_archive / "full" / f"wall_{test_id:03d}.npz", pooled)
        except (AssertionError, ValueError, KeyError, OSError) as exc:
            reason = f"{type(exc).__name__}: {str(exc).strip()}"
        status.append(dict(test_id=test_id, passed=not reason, reason=reason,
                           affine_max_abs_defect=affine, archive_max_abs_flux_defect_um_per_s=pointwise))
        for method in ("nonlocal_replay", "fem_weak", "local_ad", "local_FEM"):
            values = checked[method] if checked else dict(flux_rms_um_per_s=None, flux_rms_d03=None,
                                                          flux_rms_d05=None, particles_reached_at_saved_times=None)
            results.append(dict(test_id=test_id, method=method, passed=not reason, reason=reason, **values))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "particle_flux.csv", results)
    write_csv(output / "flux_coverage.csv", status)
    failures = {r["test_id"]: r["reason"] for r in status if not r["passed"]}
    summary = dict(total_test_ids=len(cases), passed_ids=[r["test_id"] for r in status if r["passed"]],
                   failed_or_missing=failures, nominal_d_um=0.4, positive_times_s=list(range(35,351,35)),
                   particles_per_case=6, wall_samples_per_particle=256,
                   quantity="RMS of signed normalized-concentration flux -D ∂n q in micrometres/second",
                   weighting="Equal weight for each positive time, particle arclength across 6 walls",
                   reconstruction="Nodal KKS q, fitted P1 at wall, inward d and 2d, outward three-point derivative",
                   maximum_affine_normal_defect=max((r["affine_max_abs_defect"] for r in status if r["passed"]),default=None),
                   maximum_archive_point_flux_difference=max((r["archive_max_abs_flux_defect_um_per_s"] for r in status if r["passed"]), default=None),
                   source_receipt_sha256=sha(wall_archive / "full/receipt.json"), method_means={})
    for method in METHODS:
        passed = [r for r in results if r["method"] == method and r["passed"]]
        if passed:
            summary["method_means"][method] = dict(
                rms_um_per_s=float(np.mean([r["flux_rms_um_per_s"] for r in passed])),
                contacts=sum(r["particles_reached_at_saved_times"] for r in passed))
    (output/"flux_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(f"Matched particle wall reconstruction: {len(cases)-len(failures)}/{len(cases)} geometries.")
    if failures:
        print(f"See {output/'flux_coverage.csv'} for the excluded paired reconstructions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "wall-archive", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
