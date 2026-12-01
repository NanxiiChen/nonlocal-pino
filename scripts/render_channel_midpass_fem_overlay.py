"""Overlay each accepted local FEM zero-phase interface on its frozen channel prediction."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ml_collections import ConfigDict
import numpy as np

from examples.channel_nsch2d.geometry import validate_mesh_queries, with_nominal
from examples.channel_nsch2d.problem import identity, walls
from examples.channel_nsch2d.response_queries import protocol
from scripts.render_channel_prediction_extension import draw_grid, load_predictions, query, read
from scripts.render_channel_terminal_gallery import centroid_history, write_rows


STEM = "channel-midpass24-fem-overlay"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matched_reference(reference_root, draw_id, a, points, time, prediction, c):
    """Join one checked spatial/temporal reference to its independent frozen prediction."""
    directory = reference_root / f"case_{draw_id:03d}"
    file = directory / "bdf-fine.npz"
    gate_path = directory / "reference-validation.json"
    gate = read(gate_path)
    case_config = ConfigDict(read(directory / "config.json"))
    expected = json.loads(json.dumps(identity(with_nominal(c, a))))
    if (gate["status"] != "passed" or gate["common_queries"]["status"] != "passed"
            or gate["common_queries"]["protocol"] != protocol(c, [96, 40])
            or gate["identity"] != expected or identity(case_config) != identity(with_nominal(c, a))
            or Path(gate["reference"]).resolve() != file.resolve()):
        raise ValueError(f"Missing or mismatched independent FEM validation for draw {draw_id}")
    for k in ("space", "time"):
        for name, limit in (("phi", c.reference.phase_tolerance), ("velocity", c.reference.velocity_tolerance),
                            ("pressure", c.reference.pressure_tolerance)):
            if gate["limits"][name] != limit or any(check[k][name]["maximum_time"] >= limit or
                    not np.isfinite(check[k][name]["maximum_time"])
                    for check in (gate["checks"], gate["common_queries"]["checks"])):
                raise ValueError(f"Failed {k} refinement of {name} for draw {draw_id}")
    fine = read(file.with_suffix(".json"))
    if (fine["grid"] != list(case_config.reference.fine_grid) or fine["dt"] != case_config.reference.refined_dt
            or fine["time_scheme"] != case_config.reference.time_scheme or fine["time_scheme"] != "bdf2"
            or fine["formulation"] != "Full implicit matched-property NS-CH; zero hydrodynamic outlet traction"):
        raise ValueError(f"Unexpected fine discretization for draw {draw_id}")
    np.testing.assert_array_equal(fine["amplitudes"], a)
    np.testing.assert_array_equal(query(a, c), points)
    validate_mesh_queries(points, a, c, fine["grid"][0])
    with np.load(file, allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["amplitudes"], a)
        np.testing.assert_array_equal(ref["points"], points)
        times = ref["time"]
        np.testing.assert_array_equal(times, np.linspace(0, c.physical.terminal_time, c.reference.snapshots))
        found = np.flatnonzero(times == time)
        fields = ref["fields"]
        if (json.loads(str(ref["identity_json"])) != expected or len(found) != 1
                or fields.shape != (13, 3840, 5) or not np.isfinite(fields).all()):
            raise ValueError(f"Inconsistent physical fields or saved time on draw {draw_id}")
        ref_phase = fields[found[0], :, 0].copy()
    if not ref_phase.min() < 0 < ref_phase.max():
        raise ValueError(f"No t={time:g} fine FEM droplet for draw {draw_id}")
    delta = prediction.astype(np.float64) - ref_phase
    error_norm, reference_norm = np.linalg.norm(delta), np.linalg.norm(ref_phase)
    x, y = points.reshape(96, 40, 2).transpose(2, 0, 1)
    lower, upper = walls(x[:, 0], a, c, xp=np)
    area = (c.geometry.length / 96) * (upper - lower)[:, None] / 40
    obs = centroid_history(x, y, ref_phase.reshape(1, 96, 40), area)
    row = dict(phase_error_pct=100 * error_norm / reference_norm, error_norm=error_norm, reference_norm=reference_norm,
               fem_phase_min=ref_phase.min(), fem_phase_max=ref_phase.max(), fem_droplet_area=obs["area"][0],
               fem_centroid_x=obs["x"][0], fem_centroid_y=obs["y"][0], reference=str(file.resolve()),
               fem_time_step=fine["dt"], fem_grid_x=fine["grid"][0], fem_grid_y=fine["grid"][1],
               refinement_status=gate["status"])
    provenance = dict(draw_id=int(draw_id), source=str(file.resolve()), source_sha256=digest(file),
                      gate=str(gate_path.resolve()), gate_sha256=digest(gate_path), frame_index=int(found[0]))
    provenance["refinement_max_relative_l2"] = {
        control: {
            name: max(check[control][name]["maximum_time"]
                      for check in (gate["checks"], gate["common_queries"]["checks"]))
            for name in ("phi", "velocity", "pressure")
        } for control in ("space", "time")
    }
    provenance["solver_seconds"] = {
        name: read(directory / f"bdf-{name}.json")["seconds"]
        for name in ("coarse", "time", "fine")
    }
    provenance["maximum_flux_imbalance"] = gate["maximum_flux_imbalance"]
    provenance["maximum_wall_speed_l2"] = gate["maximum_wall_speed_l2"]
    return ref_phase, row, provenance


def render(archive, reference_root, output):
    spec, c, ids, amplitudes, points, predictions, time, receipt = load_predictions(archive)
    if digest(receipt["checkpoint"]) != receipt["checkpoint_sha256"]:
        raise ValueError("Frozen predictions point to different checkpoint bytes")
    cohort = read(reference_root / "cohort-refinement.json")
    if cohort["failed"] or cohort["passed"] != list(map(int, ids)):
        raise ValueError("The independent FEM cohort is incomplete")
    references, measured, sources = [], [], []
    for draw_id, a, xy, phi in zip(ids, amplitudes, points, predictions, strict=True):
        ref, row, source = matched_reference(reference_root, draw_id, a, xy, time, phi, c)
        references.append(ref)
        measured.append(row)
        sources.append(source)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        sample_numbers = range(1, len(ids) + 1)
        rows, contours = draw_grid(stage, STEM, spec, c, ids, amplitudes, points, predictions, time,
                                   labels=[f"Sample {n:02d}" for n in sample_numbers], fem_phases=references)
        for i, (row, metric, paths, source) in enumerate(zip(rows, measured, contours, sources, strict=True)):
            row["sample_number"] = source["sample_number"] = sample_numbers[i]
            row.update(metric)
            row["fem_contour_components"] = len(paths)
            source["zero_phase_paths_xy"] = [path.tolist() for path in paths]
            a = amplitudes[i]
            for path in paths:
                low, high = walls(path[:, 0], a, c, xp=np)
                if np.any(path[:, 1] < low - 1e-12) or np.any(path[:, 1] > high + 1e-12):
                    raise ValueError(f"FEM contour leaves channel {ids[i]}")
        write_rows(stage / f"{STEM}.csv", rows)
        errors = np.array([row["phase_error_pct"] for row in rows])
        report = dict(
            checkpoint=receipt["checkpoint"], checkpoint_sha256=receipt["checkpoint_sha256"],
            predictions=str(archive.resolve()), predictions_sha256=digest(archive),
            reference_root=str(reference_root.resolve()), model_time=time, normalized_time=time / c.physical.terminal_time,
            fem_wall_seconds=cohort["seconds"], fem_workers=cohort["workers"],
            selection="All 24 frozen spline-wall draws 3 to 26; saved frame selected from the earlier 3 FEM cases",
            sample_numbering="Samples 01–24 follow the frozen draw order. The draw_id locates the archived reference.",
            metric="Instantaneous spatial relative L2 in percent at all 3840 equal-weight original mapped queries",
            field="Unmodified PINO phase, Gouraud shading at original mapped points, constant extension to the wall",
            contours="Every displayed curve is the fine local FEM zero contour at the same time and queries",
            phase_limits=spec["style"]["limits"], cmap=spec["style"]["cmap"], figure_mm=[170, 105],
            font=spec["style"]["font_file"], mean_phase_error_pct=float(errors.mean()),
            median_phase_error_pct=float(np.median(errors)), min_phase_error_pct=float(errors.min()),
            max_phase_error_pct=float(errors.max()), sources=sources)
        (stage / f"{STEM}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for suffix in ("pdf", "png", "csv", "json"):
            (stage / f"{STEM}.{suffix}").replace(output / f"{STEM}.{suffix}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.archive, args.reference_root, args.output)
