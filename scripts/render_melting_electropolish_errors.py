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


def collect(main):
    case = main["example"]
    source_path = Path(main["historical_companion_source_figure"])
    source = json.loads(source_path.read_text())
    approval = json.loads((ROOT / "assets/pino-case-coverage" / f"{case}-phase-errors.json").read_text())
    source_pdf = Path(source["outputs"]["pdf"])
    source_hash = digest(source_path)
    pdf_hash = digest(source_pdf)
    if (source_hash != approval["source_figure_sha256"] or pdf_hash != approval["main_pdf_sha256"]
            or source["checkpoint"] != approval["checkpoint"]):
        raise ValueError(f"{case} historical companion source differs from the approved export")
    times = np.asarray(source["metric_times"])
    shown = np.linspace(0, 1, 5)
    frames = [int(np.flatnonzero(np.isclose(times, t, rtol=0, atol=1e-12)).item()) for t in shown]
    selected = {r["index"]: r for r in source["selected"]}
    rows = []
    if case == "electropolish2d":
        spec = json.loads(Path(main["original_style_specification"]).read_text())
        report = json.loads(Path(spec["evaluation"]).read_text())
        if report["model"] != source["checkpoint"] or report["count"] != 64:
            raise ValueError("Electropolish checkpoint or cohort mismatch")
        take = report["regular_time_indices"]
        with np.load(spec["prediction"], allow_pickle=False) as bundle:
            predictions = bundle["prediction"]
            surf_ids = bundle["surface_ids"]
            coordinates = {k: bundle[k] for k in ("X", "Y", "time")}
        np.testing.assert_array_equal(times, coordinates["time"][take])
    for record in source["records"]:
        sample_id = record["index"]
        with np.load(record["reference"], allow_pickle=False) as ref:
            if case == "icemelting3d":
                with np.load(record["prediction"], allow_pickle=False) as pred:
                    for key in ("points", "time", "parameters"):
                        np.testing.assert_array_equal(pred[key], ref[key])
                    p = pred["prediction"]
                np.testing.assert_array_equal(ref["time"], times)
                r = ref["phi"]
                expected_shape = (5, 24**3)
            else:
                if record["prediction"] != spec["prediction"]:
                    raise ValueError(f"Prediction archive mismatch at ID {sample_id}")
                for key, value in coordinates.items():
                    np.testing.assert_array_equal(value, ref[key])
                meta = json.loads(str(ref["metadata_json"]))
                if meta["index"] != sample_id or meta["surface_id"] != surf_ids[sample_id]:
                    raise ValueError(f"Interface identity mismatch at ID {sample_id}")
                p = predictions[sample_id, take, ..., 0]
                r = ref["fields"][take, ..., 0]
                expected_shape = (21, 51, 101)
            if p.shape != expected_shape:
                raise ValueError(f"Unexpected {case} phase-field dimensions {p.shape}")
            value = error(p, r)
            np.testing.assert_allclose(value, record["error"], atol=1e-13, rtol=0)
            if sample_id in selected:
                panel_errors = [error(p[k], r[k]) for k in frames]
                np.testing.assert_allclose(panel_errors, selected[sample_id]["panel_errors"], atol=1e-13, rtol=0)
            rows.append(dict(sample_id=sample_id, phase_relative_l2_pct=100*value))
    if len(rows) != 64 or len({r["sample_id"] for r in rows}) != 64:
        raise ValueError(f"Incomplete {case} cohort")
    ranked = sorted(rows, key=lambda r: (r["phase_relative_l2_pct"], r["sample_id"]))
    for rank, row in enumerate(ranked, 1):
        row.update(rank=rank, main_figure_role=ROLES.get(rank, ""))
    selected_ids = [ranked[i-1]["sample_id"] for i in ROLES]
    if selected_ids != list(selected) or selected_ids != approval["selected_ids"]:
        raise ValueError(f"{case} historical companion figure uses different IDs")

    with fitz.open(source_pdf) as pdf:
        plot_text = pdf[0].get_text().splitlines()
    required_labels = set(ROLES.values()) | {f"t* = {t:.2f}" for t in shown}
    if not required_labels.issubset(plot_text):
        raise ValueError(f"{case} PDF missing a rank or display time")
    proof = dict(source_figure=str(source_path), source_figure_sha256=source_hash,
                 checkpoint=source["checkpoint"], checkpoint_sha256=digest(source["checkpoint"]),
                 numerical_reference=main["reference_kind"], all_saved_phase_scores_checked=64,
                 displayed_snapshot_errors_checked=15, metric_times=times.tolist(),
                 displayed_times_seconds=(shown*5).tolist(), selected_ids=selected_ids,
                 main_pdf_sha256=pdf_hash)
    command = ("env OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/pino-pdf-audit "
               ".venv/bin/python -m scripts.render_melting_electropolish_errors "
               "--assets assets/pino-case-coverage")
    proof.update(redraw_from_csv=command, verify_with_archived_fields=command + " --verify-fields")
    return sorted(rows, key=lambda r: r["sample_id"]), proof


def draw(base, xlabel):
    with base.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    ids = np.array([int(row["sample_id"]) for row in rows])
    scores = np.array([float(row["phase_relative_l2_pct"]) for row in rows])
    if ids.shape != (64,) or np.any(np.diff(ids) != 1) or not np.isfinite(scores).all():
        raise ValueError(f"Incomplete or unordered phase-error table: {base}")
    sorted_positions = np.lexsort((ids, scores))
    roles = np.full(ids.shape, "", dtype=object)
    for rank, position in enumerate(sorted_positions, 1):
        roles[position] = ROLES.get(rank, "")
        if (int(rows[position]["rank"]) != rank
                or rows[position]["main_figure_role"] != roles[position]):
            raise ValueError(f"Rank {rank} or selection disagrees at ID {ids[position]}")
    use_ratio = xlabel == "Ellipsoid ID"
    if use_ratio:
        scores = scores / 100
    with mpl.rc_context(style()):
        fig, ax = plt.subplots(figsize=(170/25.4, 53/25.4))
        others = roles == ""
        ax.plot(ids[others], scores[others], linestyle="none", marker="o", ms=3.0, color="#3C5488")
        for rank, label in ROLES.items():
            n = sorted_positions[rank-1]
            ax.plot(ids[n], scores[n], linestyle="none", marker="D", ms=4, color="#E64B35")
            offset = -5 if label == "Best" else 5
            leader = None
            if xlabel == "Interface ID" and label == "Middle":
                offset = 20
                leader = dict(arrowstyle="-", color="#555555", lw=0.4)
            ax.annotate(f"{label} {ids[n]}", (ids[n], scores[n]),
                        xytext=(0, offset), textcoords="offset points", arrowprops=leader,
                        ha="center", va="top" if offset < 0 else "bottom", fontsize=6,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.35))
        first = ids[0]
        ax.set_xticks([first, *range(((first//8)+1)*8, ids[-1]-1, 8), ids[-1]])
        ax.set(xlabel=xlabel, ylabel="Phase relative L² error" if use_ratio else "Phase relative L² error (%)")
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
    manifest = json.loads((ROOT/"artifacts/pino_main_figures.json").read_text())
    figures = {r["example"]: r for r in manifest["figures"]}
    for name, xlabel in CASES.items():
        if args.case is not None and name != args.case:
            continue
        base = args.assets/(name+"-phase-errors")
        if args.verify_fields:
            rows, proof = collect(figures[name])
            with base.with_suffix(".csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            base.with_suffix(".json").write_text(json.dumps(proof, indent=2)+"\n")
        draw(base, xlabel)
