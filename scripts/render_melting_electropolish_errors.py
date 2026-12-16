"""Draw the two 64-ID phase-error supplements; optionally replay the nodal norms."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import fitz
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import style
from scripts.prepare_ranked_main_fields import error


ROOT = Path(__file__).resolve().parents[1]
CASES = {"icemelting3d": "Ellipsoid ID", "electropolish2d": "Interface ID"}
ROLES = {1: "Best", 32: "Middle", 64: "Worst"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


TABLE = ROOT / "artifacts/pino_best_nonlocal_table_main.json"
COMPANIONS = ROOT / "reports/companion-checkpoints"


def featured(case):
    """Resolve weights from the published main figure, never its original style template."""
    row, = [r for r in json.loads(TABLE.read_text())["rows"] if r["example"] == case]
    gallery = row["gallery"]
    main, = [f for f in json.loads((ROOT/"artifacts/pino_main_figures.json").read_text())["figures"]
             if f["example"] == case]
    path = ROOT / gallery["source_receipt"]
    source = json.loads(path.read_text())
    pdf = gallery["exports"]["pdf"]
    if (path != Path(main["source_figure"]) or pdf["source"] != main["pdf"]
            or digest(ROOT / pdf["source"]) != pdf["sha256"]
            or source["checkpoint"] != row["checkpoint"]
            or source["checkpoint_sha256"] != row["checkpoint_sha256"]
            or digest(row["checkpoint"]) != row["checkpoint_sha256"]):
        raise ValueError(f"{case} checkpoint or PDF differs from the main results table")
    first = 2 if case == "icemelting3d" else 0
    ids = list(range(first, first + 64))
    if ([r["index"] for r in source["records"]] != ids or [s["id"] for s in row["scores"]] != ids
            or gallery["time_units"] != "seconds" or gallery["times"] != [0, 1.25, 2.5, 3.75, 5]):
        raise ValueError(f"{case} unexpected main cohort or physical times")
    proof = dict(source_figure=str(path), source_figure_sha256=digest(path),
                 checkpoint=row["checkpoint"], checkpoint_sha256=row["checkpoint_sha256"],
                 checkpoint_step=row["checkpoint_step"], numerical_reference=main["reference_kind"],
                 main_pdf_sha256=pdf["sha256"], displayed_times_seconds=gallery["times"])
    return row, source, proof


def ice_cache(source, proof):
    path = COMPANIONS / "ice/manifest.json"
    cache = json.loads(path.read_text())
    spec = json.loads(Path(source["input_spec"]).read_text())
    if (any(cache[k] != proof[k] for k in ("checkpoint", "checkpoint_sha256", "source_figure_sha256"))
            or cache["config"] != source["config"] or cache["times_seconds"] != proof["displayed_times_seconds"]
            or cache["replay_tolerance"] != spec["replay_tolerance"]
            or spec["surface_axis_points"] != 128 or spec["slice_index"] != 64):
        raise ValueError("Ice replay disagrees with the main model, times or grid")
    for rec, saved in zip(source["records"], cache["records"], strict=True):
        if (any(saved[k] != rec[k] for k in ("index", "reference", "prediction"))
                or digest(saved["slice_prediction"]) != saved["sha256"]):
            raise ValueError(f"Ice replay or ID mismatch at {rec['index']}")
    return path, cache, spec


def electro_display(source):
    path = Path(source["score_receipt"]).with_name("phase_display_fields.npz")
    receipt = json.loads(Path(source["score_receipt"]).read_text())
    if any(receipt[k] != source[k] for k in ("checkpoint", "checkpoint_sha256", "config")):
        raise ValueError("FD101 display bundle is from a different model")
    with np.load(path, allow_pickle=False) as display:
        fields = dict(display)
    if any(fields[k].shape != (64, 5, 51, 101) for k in ("reference", "prediction")):
        raise ValueError("Expected 64 × 5 FD101 display fields")
    return path, fields


def collect(case):
    row, source, proof = featured(case)
    times = np.asarray(source["metric_times"])
    shown = np.asarray(proof["displayed_times_seconds"]) / 5
    frames = [int(np.flatnonzero(np.isclose(times, t, rtol=0, atol=1e-12)).item()) for t in shown]
    selected = {r["index"]: r for r in source["selected"]}
    rows = []
    if case == "electropolish2d":
        path, display = electro_display(source)
        history = COMPANIONS / "electropolish/phase_history.npz"
        with np.load(history, allow_pickle=False) as bundle:
            if str(bundle["checkpoint_sha256"]) != proof["checkpoint_sha256"]:
                raise ValueError("FD101 history has different weights")
            np.testing.assert_allclose(times, bundle["time"], atol=1e-15, rtol=0)
            predictions, surf_ids = bundle["prediction"], bundle["surface_ids"]
            coordinates = {k: bundle[k] for k in ("X", "Y")}
        np.testing.assert_allclose(predictions[:, frames], display["prediction"], atol=2e-6, rtol=0)
        proof.update(prediction_history=str(history), prediction_history_sha256=digest(history),
                     display_fields=str(path), display_fields_sha256=digest(path))
    gaps = []
    for record, score in zip(source["records"], row["scores"], strict=True):
        i = record["index"]
        with np.load(record["reference"], allow_pickle=False) as ref:
            if case == "icemelting3d":
                with np.load(record["prediction"], allow_pickle=False) as pred:
                    for key in ("points", "time", "parameters"):
                        np.testing.assert_array_equal(pred[key], ref[key])
                    p = pred["prediction"]
                np.testing.assert_array_equal(ref["time"], times)
                r = ref["phi"]
                expected_shape = (5, 24**3)
                panels = p[frames]
            else:
                for key, value in coordinates.items():
                    np.testing.assert_array_equal(value, ref[key])
                meta = json.loads(str(ref["metadata_json"]))
                if meta["index"] != i or meta["surface_id"] != surf_ids[i] or meta["kind"] != "local101":
                    raise ValueError(f"Interface identity mismatch at ID {i}")
                take = [int(np.flatnonzero(np.isclose(ref["time"], t, rtol=0, atol=1e-14)).item())
                        for t in times]
                p, r = predictions[i], ref["fields"][take, ..., 0]
                expected_shape = (21, 51, 101)
                panels = display["prediction"][i]
                np.testing.assert_array_equal(display["reference"][i], r[frames])
            if p.shape != expected_shape:
                raise ValueError(f"Unexpected {case} phase-field dimensions {p.shape}")
            value = error(p, r)
            np.testing.assert_allclose(value, score["pooled"], rtol=3e-6 if case == "electropolish2d" else 0,
                                       atol=2e-8 if case == "electropolish2d" else 1e-13)
            gaps.append(abs(value-score["pooled"]))
            panel_errors = [error(field, r[k]) for field, k in zip(panels, frames, strict=True)]
            np.testing.assert_allclose(panel_errors[-1], score["terminal"], atol=1e-13, rtol=0)
            if i in selected:
                np.testing.assert_allclose(panel_errors, selected[i]["panel_errors"], atol=1e-13, rtol=0)
            # Keep the published scores and rank ordering even if a GPU replay rounds differently.
            rows.append(dict(sample_id=i, phase_relative_l2_pct=100*score["pooled"],
                             terminal_phase_relative_l2=score["terminal"]))
    ranked = sorted(rows, key=lambda r: (r["phase_relative_l2_pct"], r["sample_id"]))
    for rank, result in enumerate(ranked, 1):
        result.update(rank=rank, main_figure_role=ROLES.get(rank, ""))
    selected_ids = [ranked[i-1]["sample_id"] for i in ROLES]
    if selected_ids != list(selected) or selected_ids != [r["id"] for r in row["gallery"]["ranking"]]:
        raise ValueError(f"{case} main figure uses different IDs")
    command = ("env OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts:/tmp/pino-pdf-audit "
               ".venv/bin/python -m scripts.render_melting_electropolish_errors "
               "--assets assets/pino-case-coverage")
    proof.update(all_saved_phase_scores_checked=64, displayed_snapshot_errors_checked=15,
                 metric_times=times.tolist(), selected_ids=selected_ids, score_source=str(TABLE),
                 pooled_replay_max_abs=max(gaps), redraw_from_csv=command,
                 verify_with_archived_fields=command + " --verify-fields")
    return rows, proof


def draw(base, xlabel):
    with base.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    ids = np.array([int(row["sample_id"]) for row in rows])
    scores = np.array([float(row["phase_relative_l2_pct"]) for row in rows]) / 100
    if ids.shape != (64,) or np.any(np.diff(ids) != 1) or not np.isfinite(scores).all():
        raise ValueError(f"Incomplete or unordered phase-error table: {base}")
    sorted_positions = np.lexsort((ids, scores))
    roles = np.full(ids.shape, "", dtype=object)
    for rank, position in enumerate(sorted_positions, 1):
        roles[position] = ROLES.get(rank, "")
        if (int(rows[position]["rank"]) != rank
                or rows[position]["main_figure_role"] != roles[position]):
            raise ValueError(f"Rank {rank} or selection disagrees at ID {ids[position]}")
    with mpl.rc_context(style()):
        fig, ax = plt.subplots(figsize=(170/25.4, 53/25.4))
        others = roles == ""
        ax.plot(ids[others], scores[others], linestyle="none", marker="o", ms=3.0, color="#3C5488")
        for rank, label in ROLES.items():
            n = sorted_positions[rank-1]
            ax.plot(ids[n], scores[n], linestyle="none", marker="D", ms=4, color="#E64B35")
            offset = -5 if label == "Best" else 5
            leader = None
            if label == "Middle":
                offset = 20
                leader = dict(arrowstyle="-", color="#555555", lw=0.4)
            ax.annotate(f"{label} {ids[n]}", (ids[n], scores[n]),
                        xytext=(0, offset), textcoords="offset points", arrowprops=leader,
                        ha="center", va="top" if offset < 0 else "bottom", fontsize=6,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.35))
        first = ids[0]
        ax.set_xticks([first, *range(((first//8)+1)*8, ids[-1]-1, 8), ids[-1]])
        ax.set(xlabel=xlabel, ylabel="Phase relative L² error")
        ax.spines[["right","top"]].set_visible(False)
        ax.margins(x=.025, y=.18)
        fig.subplots_adjust(left=.089, right=.981, bottom=.225, top=.95)
        fig.savefig(base.with_suffix(".pdf"), metadata={"CreationDate":None,"ModDate":None})
        fig.savefig(base.with_suffix(".png"), dpi=300)
        plt.close(fig)
    with fitz.open(base.with_suffix(".pdf")) as pdf:
        page = pdf[0]
        spans = [s for block in page.get_text("dict")["blocks"] for line in block["lines"] for s in line["spans"]]
        if (page.get_images() or not spans or not all(page.search_for(label) for label in ROLES.values())
                or any("Helvetica" not in s["font"] or not 4.99<=s["size"]<=7.01
                       or not page.rect.contains(fitz.Rect(s["bbox"])) for s in spans)):
            raise ValueError(f"Failed paper PDF audit: {base}")
        for xref, _, _, name, *_ in page.get_fonts():
            if "Helvetica" not in name or not pdf.extract_font(xref)[3]:
                raise ValueError(f"Missing embedded Helvetica: {base}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--case", choices=tuple(CASES))
    parser.add_argument("--verify-fields", action="store_true", help="Regenerate the plotted CSVs from the server's archived fields")
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    for name, xlabel in CASES.items():
        if args.case is not None and name != args.case:
            continue
        base = args.assets/(name+"-phase-errors")
        if args.verify_fields:
            rows, proof = collect(name)
            with base.with_suffix(".csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            base.with_suffix(".json").write_text(json.dumps(proof, indent=2)+"\n")
        draw(base, xlabel)
