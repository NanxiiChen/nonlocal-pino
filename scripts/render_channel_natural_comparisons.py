"""Publish the natural channel's three-method comparison and five-case phase violin.

From the repository root, using the audited training and evaluation files:
PYTHONPATH=.:src:/tmp/pino-pdf-audit OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.render_channel_natural_comparisons
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

from scripts.local_trend import smooth_interval
from scripts.pino_comparison_plot import COLORS, FONT, METHODS, draw_log_violin, panels, save, style
from scripts.render_case_phase_violins import CHANNEL_SCORES, cohort_data, read_rows, render_cohorts
from scripts.render_channel_three_method64 import ERROR_COLUMNS, FIELDS, ROOT, comparison, export_csv


LABELS = ("Nonlocal (natural)", "Local AD", "FEM PINO")
CONVERGENCE = "channel-natural-convergence"
DISTRIBUTION = "channel-natural-distribution64"
VIOLINS = "phase-error-violins"
ARTIFACTS = ROOT / "artifacts"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired_scores(accepted, final, historical):
    arms, identities, errors = comparison(historical, CHANNEL_SCORES)
    if (final["status"] != "completed" or final["heldout_overlap"] != 0
            or final["final_step"] != accepted["iterations"] or final["final_step"] != 20000
            or final["checkpoint_sha256"] != accepted["checkpoint_sha256"]
            or final["baseline_report_sha256"] != digest(historical)
            or final["times"] != read(historical)["times"]
            or [(c["sample_number"], c["draw_id"]) for c in final["cases"]] != identities):
        raise ValueError("Natural checkpoint and original controls must use the same 64-case FEM cohort")
    for i, case in enumerate(final["cases"]):
        for j, field in enumerate(FIELDS):
            norms = case["norms"][field]
            reference_norms = [arm["cases"][i]["norms"][field]["denominator"] for arm in arms]
            np.testing.assert_array_equal(reference_norms, [norms["denominator"]] * len(arms))
            np.testing.assert_allclose(norms["error"], np.sqrt(norms["numerator"] / norms["denominator"]),
                                       atol=0, rtol=1e-12)
            errors[i, 0, j] = norms["error"]
    stats = accepted["heldout_statistics"]
    natural = {s: {f: stats[f][f"candidate_{s}_pct"] / 100 for f in FIELDS} for s in ("mean", "median")}
    return [natural, *arms[1:]], identities, errors


def development(accepted, comparison_case, study):
    steps = comparison_case["steps"]
    reference = accepted["development"]["reference"]
    if steps != list(range(0, 20001, 500)) or comparison_case["monitor_ids"] != [reference]:
        raise ValueError("Expected 41 matched records on one development geometry")
    audit = {(row["step"], row["field"]): row for row in accepted["development"]["matched_steps"]}
    if len(audit) != 41 * len(FIELDS):
        raise ValueError("Incomplete development control comparison")
    sources = [study / "training/metrics.jsonl", *(Path(a["monitor"]) for a in comparison_case["arms"][1:])]
    curves = []
    for source in sources:
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        if [r["step"] for r in rows] != steps or any(row["reference"] != reference for row in rows):
            raise ValueError(f"Mismatched development steps or FEM reference in {source}")
        curves.append([[row[f] for f in FIELDS] for row in rows])
    curves = np.array(curves, dtype=float).transpose(1, 0, 2)
    for j, field in enumerate(FIELDS):
        np.testing.assert_allclose(curves[:, 0, j] * 100,
            [audit[step, field]["candidate_pct"] for step in steps], atol=0, rtol=1e-12)
    return np.asarray(steps), curves, sources


def render_methods(output, case, steps, curves, errors, costs):
    convergence = output / CONVERGENCE
    with convergence.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("step", "method", *ERROR_COLUMNS))
        for step, observation in zip(steps, curves, strict=True):
            for name, values in zip(METHODS, observation, strict=True):
                writer.writerow((step, name, *values))
    smoothing = dict(case["smoothing"])
    if smoothing.pop("kind") != "circular_residual":
        raise ValueError("Expected the historical single-geometry confidence interval")
    layout = {"fields": case["fields"], "convergence_ylabel": "Rel. L² error"}
    with matplotlib.rc_context(style()):
        fig, axes, size = panels(layout, distribution=False)
        for j, ax in enumerate(axes):
            for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
                raw = curves[:, i, j]
                trend = smooth_interval(steps, raw, **smoothing)
                ax.plot(steps, raw, color=color, lw=.55, alpha=.35)
                ax.fill_between(trend["x"], trend["lower"], trend["upper"], color=color, alpha=.18, lw=0)
                ax.plot(trend["x"], trend["smooth"], color=color, lw=1.05, label=label)
            ax.set_xticks([0, 5000, 10000, 15000, 20000], ["0", "5k", "10k", "15k", "20k"])
            ax.set_xlabel("Step")
        legends = [f"{label} · {costs[m]['hours']:.2f} h\n{costs[m]['device']}"
                   for label, m in zip(LABELS, METHODS, strict=True)]
        handles, _ = axes[0].get_legend_handles_labels()
        fig.legend(handles, legends, ncol=3, loc="upper center",
                   bbox_to_anchor=(.53, .995), columnspacing=2.6, handlelength=2.3)
        save(fig, convergence, size)

        fig, axes, size = panels(layout, distribution=True)
        for j, ax in enumerate(axes):
            for i, color in enumerate(COLORS):
                draw_log_violin(ax, errors[:, i, j], i, color)
            ax.set_xticks(range(3), ["Nonlocal\n(natural)", "Local\nAD", "FEM\nPINO"])
            ax.margins(x=.12)
        save(fig, output / DISTRIBUTION, size)


def main(output):
    accepted_path = ARTIFACTS / "channel_natural_neumann20k.json"
    original_path = ARTIFACTS / "channel_three_method64.json"
    traces_path = ARTIFACTS / "pino_three_method_figures.json"
    timing_path = ARTIFACTS / "pino_training_wall_costs.json"
    accepted = read(accepted_path)
    study = Path(accepted["study_root"])
    for key in ["final64/heldout64.json", "training/metrics.jsonl", "execution.jsonl"]:
        if digest(study / key) != accepted["evidence_sha256_relative_to_study"][key]:
            raise ValueError(f"Unexpected natural training or evaluation source {key}")
    heldout_path = study / "final64/heldout64.json"
    final = read(heldout_path)
    arms, identities, errors = paired_scores(accepted, final, original_path)
    case, = [c for c in read(traces_path)["cases"] if c["example"] == "channel_nsch2d"]
    steps, curves, monitors = development(accepted, case, study)
    historical = read(original_path)
    if ([(a["method"], a["checkpoint"]) for a in case["arms"]]
            != [(a["method"], a["checkpoint"]) for a in historical["arms"]]):
        raise ValueError("Original monitored and frozen evaluation arms differ")
    hardware = [gpu["model"] for gpu in accepted["hardware"]]
    if hardware != ["NVIDIA RTX 6000D"] * 2 or "RTX PRO 6000" not in read(ARTIFACTS / "channel_local_ad_validation.json")["gpu"]:
        raise ValueError("Unexpected device family for training timing")
    costs = {"nonlocal": {"device": "2 × RTX 6000D", "hours": accepted["phase_times_seconds"]["training"] / 3600}}
    historical_timing = read(timing_path)["cases"]["channel_nsch2d"]["methods"]
    for method in METHODS[1:]:
        costs[method] = {"device": "1 × RTX PRO 6000", "hours": historical_timing[method]["hours"]}
    output.mkdir(parents=True, exist_ok=True)
    export_csv((output / DISTRIBUTION).with_suffix(".csv"), arms, identities, errors)
    render_methods(output, case, steps, curves, errors, costs)
    cohorts = cohort_data()
    ids = np.asarray([draw for _, draw in identities])
    np.testing.assert_array_equal(cohorts["Two-phase channel"][0], ids)
    cohorts["Two-phase channel"] = (ids, errors[:, 0, 0])
    render_cohorts(output, cohorts)
    old_csv = CHANNEL_SCORES.parent / f"{VIOLINS}.csv"
    new_rows = read_rows(output / f"{VIOLINS}.csv")
    other_cases = [r for r in new_rows if r["case"] != "Two-phase channel"]
    if other_cases != [r for r in read_rows(old_csv) if r["case"] != "Two-phase channel"] or len(other_cases) != 256:
        raise ValueError("The four unaffected cohorts must retain all 256 published observations")
    files = [output / f"{stem}.{suffix}" for stem in (CONVERGENCE, DISTRIBUTION, VIOLINS)
             for suffix in ("png", "pdf", "csv")] + [output / f"{VIOLINS}.json"]
    sources = [accepted_path, original_path, traces_path, timing_path, heldout_path, *monitors, old_csv]
    record = dict(
        checkpoint_sha256={m: c["checkpoint_sha256"] for m, c in zip(METHODS, [final, *historical["arms"][1:]], strict=True)},
        method_labels=dict(zip(METHODS, LABELS, strict=True)), development_reference=case["monitor_ids"][0],
        development_steps=steps.tolist(), sample_numbers=[s for s, _ in identities], draw_ids=ids.tolist(),
        fields=list(FIELDS), units="fraction", relative_l2=final["evaluation"], smoothing=case["smoothing"],
        training_cost=costs, timing_scope="Cold training processes on different devices; excludes offline held-out evaluation.",
        unaffected_five_case_observations=len(other_cases), heldout_mean={m: a["mean"] for m, a in zip(METHODS, arms, strict=True)},
        sources_sha256={str(p): digest(p) for p in sources}, font=str(FONT),
        outputs={p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in files})
    (output / "comparison-figures.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "assets/channel-natural64")
    main(parser.parse_args().output)
