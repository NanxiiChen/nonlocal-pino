"""Predict frozen channel trajectories and rank a specified FEM-qualified cohort."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.render_channel_prediction_extension import COVERAGE, ROOT, encoder_data, load_predictions, query, read


PLAN24 = COVERAGE / "channel-test-extension.json"
TIMES = np.arange(13, dtype=float) / 2
MAIN_INDICES = (0, 3, 6, 9, 12)


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def trajectory_predictor(c, checkpoint):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from examples.channel_nsch2d.network import build_network, encode, fields

    if c.reference.snapshots != 13 or c.physical.terminal_time != TIMES[-1]:
        raise ValueError("Cohort time grid differs from original reference configuration")
    if jax.default_backend() != "cpu" or len(jax.devices()) != 1:
        raise ValueError("Prediction requires one CPU backend device")
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", c.train.matmul_precision)
    key, _ = jax.random.split(jax.random.PRNGKey(c.train.seed))
    model = eqx.tree_deserialise_leaves(checkpoint, build_network(c, key))
    infer = eqx.filter_jit(lambda net, data, xy, ts:
        fields(net, encode(net, data), xy, ts, data["amplitudes"], c)[..., 0])
    with np.load(Path(checkpoint).parent / "known_inputs.npz", allow_pickle=False) as bank:
        for k, v in encoder_data(bank["amplitudes"][0], c).items():
            np.testing.assert_array_equal(bank[k][0], v)

    def phase(a, xy):
        np.testing.assert_array_equal(xy, query(a, c))
        inputs = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in encoder_data(a, c).items()}
        z = np.asarray(infer(model, inputs, jnp.asarray(xy, dtype=jnp.float32),
                             jnp.asarray(TIMES, dtype=jnp.float32)))
        if z.shape != (13, 3840) or not np.isfinite(z).all():
            raise ValueError("Unexpected predicted trajectory dimensions or nonfinite phase")
        return z

    return phase, jax.__version__, eqx.__version__


def predict_all(archive, replay_archive):
    start = time.monotonic()
    old_receipt = read(COVERAGE / "channel-midpass24-predictions.json")
    if digest(replay_archive) != old_receipt["archive_sha256"]:
        raise ValueError("Unexpected t=4 prediction archive")
    spec, c, ids, coefficients, coords, old_four, old_time, _ = load_predictions(replay_archive)
    if (old_time != 4 or c.train.compute_dtype != "float32" or c.train.iterations != 20000
            or digest(spec["checkpoint"]) != old_receipt["checkpoint_sha256"]):
        raise ValueError("Unexpected model weights, precision, frame or training step")
    checkpoint = spec["checkpoint"]
    phase, jax_version, eqx_version = trajectory_predictor(c, checkpoint)
    historical_replay = []
    for source in spec["records"][1:]:
        with np.load(source["prediction"], allow_pickle=False) as old:
            a = old["amplitudes"]
            xy = query(a, c)
            np.testing.assert_allclose(xy, old["points"], rtol=0, atol=1e-13)
            np.testing.assert_array_equal(TIMES, old["time"])
            result = phase(a, xy)
            target = old["fields"][..., 0]
        diff = np.abs(result - target)
        max_abs = float(diff.max())
        rel = float(np.linalg.norm(diff.astype(float))/np.linalg.norm(target.astype(float)))
        if max_abs > 1e-4 or rel > 2e-5:
            raise ValueError(f"13-frame GPU archive replay failed: {max_abs=}, {rel=}")
        historical_replay.append(dict(source=source["prediction"], maximum_absolute=max_abs, relative_l2=rel))
    warm = time.monotonic()
    print("Frozen weights and three historical 13-frame replays passed", flush=True)
    completed, replay = [], []
    for draw_id, a, xy, earlier in zip(ids, coefficients, coords, old_four, strict=True):
        result = phase(a, xy)
        t4_diff = np.abs(result[8] - earlier)
        max_abs = float(t4_diff.max())
        if max_abs > 1e-4:
            raise ValueError(f"Independent t=4 replay failed at draw {draw_id}: {max_abs=}")
        replay.append(dict(draw_id=int(draw_id), maximum_absolute=max_abs,
                           relative_l2=float(np.linalg.norm(t4_diff.astype(float))/np.linalg.norm(earlier.astype(float)))))
        completed.append(result)
        print(f"Draw {draw_id}, 13 frames, t=4 replay max {max_abs:.3g}", flush=True)
    runtime = time.monotonic() - start
    receipt = dict(checkpoint=checkpoint, checkpoint_sha256=digest(checkpoint), config=spec["config"],
                   config_sha256=digest(spec["config"]), plan=str(COVERAGE/"channel-test-extension.json"),
                   original_t4_archive=str(replay_archive), original_t4_sha256=digest(replay_archive),
                   scope="Frozen 20k PINO on 24 new wall draws, IDs 3–26", cpu_replay_of_historical_gpu=historical_replay,
                   independent_t4_replay=replay, times_model_units=TIMES.tolist(), input_dtype="float32",
                   warm_inference_seconds=time.monotonic()-warm, total_prediction_seconds=runtime,
                   jax=jax_version, equinox=eqx_version, backend="cpu")
    archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_suffix(".partial.npz")
    np.savez_compressed(tmp, phase=np.stack(completed), ids=ids, amplitudes=coefficients, points=coords,
                        times=TIMES, receipt=json.dumps(receipt, ensure_ascii=False, allow_nan=False))
    tmp.replace(archive)
    print(f"Wrote {archive}, 312 frames in {runtime:.2f} seconds", flush=True)


def extend_predictions(plan_path, base_archive, archive):
    """Append the next 40 frozen wall draws to the qualified 24-case prediction bank."""
    from ml_collections import ConfigDict

    start = time.monotonic()
    plan = read(plan_path)
    cases = plan["new_geometries"]
    previous = read(COVERAGE / "channel-ranked24.json")
    if (cases[:24] != read(PLAN24)["new_geometries"] or len(cases) != 64
            or archive == base_archive or digest(base_archive) != previous["prediction_sha256"]):
        raise ValueError("The extension needs the published 24-case prefix and prediction archive")
    if (plan["checkpoint"] != previous["checkpoint"] or digest(plan["checkpoint"]) != previous["checkpoint_sha256"]
            or digest(plan["config"]) != previous["prediction_receipt"]["config_sha256"]):
        raise ValueError("The planned extension uses a different model or configuration")
    cfg = ConfigDict(read(plan["config"]))
    ids = np.array([row["draw_id"] for row in cases])
    coeffs = np.array([row["coefficients"] for row in cases])
    np.testing.assert_array_equal(ids, np.arange(3, 67))
    coords = np.stack([query(a, cfg) for a in coeffs])
    with np.load(base_archive, allow_pickle=False) as base:
        np.testing.assert_array_equal(base["times"], TIMES)
        np.testing.assert_array_equal(base["ids"], ids[:24])
        np.testing.assert_array_equal(base["amplitudes"], coeffs[:24])
        np.testing.assert_array_equal(base["points"], coords[:24])
        prefix = base["phase"]
        parent_receipt = json.loads(str(base["receipt"]))
    if prefix.shape != (24, 13, 3840) or prefix.dtype != np.float32 or not np.isfinite(prefix).all():
        raise ValueError("Invalid original phase bank")

    phase, jax_version, eqx_version = trajectory_predictor(cfg, plan["checkpoint"])
    replay = phase(coeffs[0], coords[0])
    difference = float(np.max(np.abs(replay - prefix[0])))
    if difference > 1e-5:
        raise ValueError(f"Frozen checkpoint failed the original 13-frame replay by {difference}")
    warm = time.monotonic()
    new_phases = np.stack([phase(a, xy) for a, xy in zip(coeffs[24:], coords[24:], strict=True)])
    elapsed = time.monotonic()
    receipt = dict(
        checkpoint=plan["checkpoint"], checkpoint_sha256=previous["checkpoint_sha256"],
        config=plan["config"], config_sha256=parent_receipt["config_sha256"],
        plan=str(plan_path), plan_sha256=digest(plan_path),
        base_archive=str(base_archive), base_sha256=previous["prediction_sha256"],
        original_t4_archive=parent_receipt["original_t4_archive"], original_t4_sha256=parent_receipt["original_t4_sha256"],
        reused_draw_ids=ids[:24].tolist(), predicted_draw_ids=ids[24:].tolist(),
        prefix_replay_draw_id=int(ids[0]), prefix_replay_max_absolute=difference,
        times_model_units=TIMES.tolist(), input_dtype="float32", backend="cpu", jax=jax_version, equinox=eqx_version,
        warm_inference_seconds=elapsed-warm, total_prediction_seconds=elapsed-start,
        timing_scope="From geometry/weights checks through 40 new CPU predictions, including compilation and one prefix replay",
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_suffix(".partial.npz")
    np.savez_compressed(tmp, ids=ids, amplitudes=coeffs, points=coords, times=TIMES,
                        phase=np.concatenate([prefix, new_phases]), receipt=json.dumps(receipt, allow_nan=False))
    tmp.replace(archive)
    print(f"Wrote {archive}: 40 new 13-frame trajectories in {elapsed-start:.2f} seconds", flush=True)


def ranked_fields(archive, reference_root, plan_path):
    from ml_collections import ConfigDict
    from examples.channel_nsch2d.problem import walls
    from scripts.prepare_ranked_main_fields import error, select
    from scripts.render_channel_midpass_fem_overlay import matched_reference

    spec = read(ROOT/"artifacts/channel_main_figure_icefire_r.json")
    plan = read(plan_path)
    count = len(plan["new_geometries"])
    expected_ids = list(range(3, 3 + count))
    if count not in (24, 64):
        raise ValueError(f"Unknown qualified channel cohort of {count} draws")
    gate = read(reference_root/"cohort-refinement.json")
    if sorted(gate["passed"]) != expected_ids or gate["failed"]:
        raise ValueError(f"Final ranking requires all {count} independent FEM refinement gates to pass")
    if digest(gate["plan"]) != digest(plan_path):
        raise ValueError("Refinement and model used different frozen geometry plans")
    c = ConfigDict(read(spec["config"]))
    with np.load(archive, allow_pickle=False) as f:
        ids, coeffs, coords, preds = (f[k] for k in ("ids", "amplitudes", "points", "phase"))
        np.testing.assert_array_equal(f["times"], TIMES)
        receipt = json.loads(str(f["receipt"]))
    np.testing.assert_array_equal(ids, [r["draw_id"] for r in plan["new_geometries"]])
    np.testing.assert_array_equal(coeffs, [r["coefficients"] for r in plan["new_geometries"]])
    if (ids.tolist() != expected_ids or preds.shape != (count, 13, 3840)
            or not np.isfinite(preds).all() or receipt["checkpoint"] != spec["checkpoint"]
            or digest(receipt["checkpoint"]) != receipt["checkpoint_sha256"]
            or digest(spec["config"]) != receipt["config_sha256"]
            or digest(receipt["original_t4_archive"]) != receipt["original_t4_sha256"]):
        raise ValueError("Invalid frozen prediction bank or model identity")
    if count == 64:
        if receipt["plan_sha256"] != digest(plan_path) or receipt["base_sha256"] != digest(receipt["base_archive"]):
            raise ValueError("Frozen prediction bank extension or prefix identity mismatch")
        with np.load(receipt["base_archive"], allow_pickle=False) as base:
            np.testing.assert_array_equal(base["phase"], preds[:24])
    lo, hi = spec["style"]["limits"]
    if preds.min() < lo or preds.max() > hi:
        raise ValueError("Shared phase color scale would clip predictions")
    score_records, rows, provenance = [], [], []
    cases = zip(ids.tolist(), coeffs, coords, preds, strict=True)
    for sample_number, (i, a, xy, prediction) in enumerate(cases, start=1):
        directory = Path(gate["case_roots"][str(i)]) if count == 64 else reference_root / f"case_{i:03d}"
        if directory.name != f"case_{i:03d}":
            raise ValueError(f"Invalid FEM directory for draw {i}: {directory}")
        at4, checked, source = matched_reference(directory.parent, i, a, xy, 4., prediction[8], c)
        local_gate = read(source["gate"])
        if not (0 <= local_gate["maximum_flux_imbalance"] < 1e-8 and 0 <= local_gate["maximum_wall_speed_l2"] < 1e-10):
            raise ValueError(f"FEM conservation or no-slip qualification failed at ID {i}")
        with np.load(source["source"], allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["time"], TIMES)
            phase = ref["fields"][..., 0]
        np.testing.assert_array_equal(phase[8], at4)
        full = error(prediction, phase)
        at_t = [error(p, r) for p, r in zip(prediction, phase, strict=True)]
        np.testing.assert_allclose(at_t[8], checked["phase_error_pct"] / 100, rtol=2e-12, atol=0)
        score_records.append(dict(index=i, error=full, all_snapshot_errors=at_t))
        rows.append(dict(sample_number=sample_number, draw_id=i, phase_relative_l2=full, terminal_phase_relative_l2=at_t[-1],
                         t4_phase_relative_l2=at_t[8], **{f"phase_relative_l2_t{t:g}": e for t,e in zip(TIMES,at_t,strict=True)}))
        provenance.append({**source, "sample_number": sample_number})

    by_id = {r["draw_id"]: r for r in rows}
    selected = select(score_records)
    for rank, entry in enumerate(sorted(score_records, key=lambda r:(r["error"],r["index"])), start=1):
        by_id[entry["index"]].update(rank=rank, main_figure_role="")
    selections, panels = [], []
    for entry in selected:
        i = entry["index"]
        where = int(np.flatnonzero(ids == i).item())
        role = entry["rank_label"]
        sample_number = by_id[i]["sample_number"]
        by_id[i]["main_figure_role"] = role
        entry["panel_errors"] = [entry["all_snapshot_errors"][k] for k in MAIN_INDICES]
        selections.append(dict(sample_number=sample_number, draw_id=i, sample_id=i, role=role,
                               rank=by_id[i]["rank"], phase_relative_l2=entry["error"],
                               panel_errors=entry["panel_errors"]))
        entry["rank_label"] = f"{role} {sample_number:02d}"
        with np.load(provenance[where]["source"], allow_pickle=False) as ref:
            target = ref["fields"][list(MAIN_INDICES), :, 0]
        x, y = coords[where].reshape(96,40,2).transpose(2,0,1)
        wx = np.linspace(0, c.geometry.length, spec["wall_plot_points"])
        wb, wt = walls(wx, coeffs[where], c, xp=np)
        panels.append(dict(p=preds[where, list(MAIN_INDICES)].reshape(5,96,40), r=target.reshape(5,96,40),
                           x=x, y=y, wx=wx, wb=wb, wt=wt, extent=[c.geometry.length,c.geometry.height]))
    return spec, rows, score_records, selected, panels, selections, provenance, receipt


def render(archive, reference_root, output, plan_path=PLAN24):
    import shutil
    from tempfile import TemporaryDirectory
    import fitz
    from PIL import Image
    from scripts.render_ranked_main_figures import render_ranked_fields
    from scripts.render_channel_terminal_gallery import write_rows

    spec, rows, records, selected, panels, selections, sources, receipt = ranked_fields(archive, reference_root, plan_path)
    count = len(rows)
    stem = f"channel-ranked{count}"
    normalized = (TIMES[list(MAIN_INDICES)] / TIMES[-1]).tolist()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        result = render_ranked_fields("channel", stage, spec, records, selected, panels, normalized, TIMES.tolist())
        for ext in (".pdf",".png"):
            shutil.move(result["outputs"][ext[1:]], stage/(stem + ext))
        with fitz.open(stage/(stem + ".pdf")) as doc:
            page = doc[0]
            labels = page.get_text().splitlines()
            if (len(doc) != 1 or not set(e["rank_label"] for e in selected).issubset(labels)
                    or any(f"t* = {t:.2f}" not in labels for t in normalized)
                    or len(page.get_image_info()) < 15):
                raise ValueError("Ranked phase gallery missing panel, geometry ID or normalized time")
            for xref, _, _, name, *_ in page.get_fonts():
                if not any(f in name for f in ("Helvetica","DejaVuSans-Oblique")) or not doc.extract_font(xref)[3]:
                    raise ValueError(f"Unexpected gallery font: {name}")
        with Image.open(stage/(stem+".png")) as image:
            size = list(image.size)
        write_rows(stage/(stem+".csv"), rows)
        report = dict(cohort=f"{count} fresh held-out spline-wall draws, IDs 3–{count+2}", cohort_count=count,
                      numbering=f"Sample 01–{count} follows the frozen draw order. draw_id and the historical selected.sample_id identify the raw geometry.",
                      selected=selections, reference="Independently qualified local mixed FEM, space/time BDF2 checks",
                      field="Unclipped physical predicted phase on original mapped queries; white dashed FEM zero contours",
                      unchanged_original_style="artifacts/channel_main_figure_icefire_r.json",
                      checkpoint=spec["checkpoint"], checkpoint_sha256=receipt["checkpoint_sha256"],
                      prediction_archive=str(archive.resolve()), prediction_sha256=digest(archive),
                      prediction_receipt=receipt, reference_root=str(reference_root.resolve()), sources=sources,
                      cohort_gate=str((reference_root/"cohort-refinement.json").resolve()),
                      metric="Equal-node phase-only relative L2 over all 13 times and all 3840 mapped points; ratios in CSV",
                      ranking=f"Ascending (full-trajectory relative L2, draw ID), 1-based ranks 1, {count//2} and {count}",
                      times_model_units=TIMES.tolist(), display_times_model_units=TIMES[list(MAIN_INDICES)].tolist(),
                      display_times_normalized=normalized, cohort_mean_phase_relative_l2=float(np.mean([r["phase_relative_l2"] for r in rows])),
                      cohort_mean_terminal_phase_relative_l2=float(np.mean([r["terminal_phase_relative_l2"] for r in rows])),
                      figure_mm=result["style"]["figure_mm"], png_dimensions=size,
                      command=f"env OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_channel_ranked24 render --archive {archive.resolve()} --reference-root {reference_root.resolve()} --output assets/pino-case-coverage",
                      prediction_command=f"env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONPATH=.:src nice -n 10 taskset -c 124,125 .venv/bin/python -m scripts.render_channel_ranked24 predict --archive {archive.resolve()} --replay-archive {receipt['original_t4_archive']}")
        if count == 64:
            # Public values on the original prefix must survive exact replay.
            with (COVERAGE / "channel-ranked24.csv").open(newline="") as stream:
                old_rows = list(csv.DictReader(stream))
            for old, new in zip(old_rows, rows[:24], strict=True):
                if (int(old["draw_id"]) != new["draw_id"] or int(old["sample_number"]) != new["sample_number"]
                        or any(float(old[key]) != new[key] for key in old if "relative_l2" in key)):
                    raise ValueError(f"Previously published score changed for draw {new['draw_id']}")
            report["plan"] = str(plan_path)
            report["plan_sha256"] = digest(plan_path)
            report["command"] += f" --plan {plan_path}"
            report["prediction_command"] = (
                "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONPATH=.:src "
                "nice -n 10 taskset -c 124,125 .venv/bin/python -m scripts.render_channel_ranked24 extend "
                f"--archive {archive.resolve()} --base-archive {receipt['base_archive']} --plan {plan_path}"
            )
            groups = {"original24": rows[:24], "additional40": rows[24:], "all64": rows}
            report["subset_phase_relative_l2"] = {}
            for label, group in groups.items():
                stats = {"count": len(group)}
                for field in ("phase_relative_l2", "t4_phase_relative_l2", "terminal_phase_relative_l2"):
                    values = np.array([row[field] for row in group])
                    stats[field] = dict(mean=float(values.mean()), median=float(np.median(values)),
                                        minimum=float(values.min()), maximum=float(values.max()))
                report["subset_phase_relative_l2"][label] = stats
        (stage/(stem+".json")).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        for ext in (".png",".pdf",".csv",".json"):
            (stage/(stem+ext)).replace(output/(stem+ext))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="action", required=True)
    job = jobs.add_parser("predict")
    job.add_argument("--archive", type=Path, required=True)
    job.add_argument("--replay-archive", type=Path, required=True)
    extension = jobs.add_parser("extend")
    extension.add_argument("--archive", type=Path, required=True)
    extension.add_argument("--base-archive", type=Path, required=True)
    extension.add_argument("--plan", type=Path, required=True)
    render_job = jobs.add_parser("render")
    render_job.add_argument("--archive", type=Path, required=True)
    render_job.add_argument("--reference-root", type=Path, required=True)
    render_job.add_argument("--output", type=Path, required=True)
    render_job.add_argument("--plan", type=Path, default=PLAN24)
    args = parser.parse_args()
    if args.action == "predict":
        predict_all(args.archive.resolve(), args.replay_archive.resolve())
    elif args.action == "extend":
        extend_predictions(args.plan.resolve(), args.base_archive.resolve(), args.archive.resolve())
    else:
        render(args.archive.resolve(), args.reference_root.resolve(), args.output, args.plan.resolve())
