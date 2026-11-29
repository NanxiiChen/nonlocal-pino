"""Freeze a genuine cold-start Spinodal PINO and verify its FEM benchmark."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean

import numpy as np

from docs.tasks.spinodal_direct_analysis import DEVELOPMENT, HELD_OUT, relative
from docs.tasks.spinodal_direct_solve import read_fields, read_json, sha256


def write_json(path, contents):
    with path.open("x") as stream:
        json.dump(contents, stream, indent=2, allow_nan=False)
        stream.write("\n")


def lock(study):
    run = study / "cold-cartesian"
    config = read_json(run / "config.json")
    summary = read_json(run / "summary.json")
    process = read_json(study / "training-process.json")
    initialization = config["initialization"]
    if (process["status"] != 0 or summary["status"] != "passed" or config["start_step"] != 0
            or summary["end_step"] != config["steps"] or config["steps"] != 40000
            or initialization["mode"] != "fresh" or initialization["seed"] != 42
            or config["source_model"] is not None or config["source_optimizer"] is not None
            or config["training_labels"] or config["fem_fields_read"]
            or config["derivative"] != "continuous-time JAX JVP"):
        raise ValueError("Expected a completed 40000-step cold-start pure JVP run")
    if config["graph"] != {"kind":"cartesian", "spacing":.012, "delta":.016, "order":32}:
        raise ValueError("The cold-start run must use the qualified compact graph")
    for role in ("model", "optimizer"):
        if sha256(Path(initialization[role])) != initialization[f"{role}_sha256"]:
            raise ValueError(f"Step-zero {role} receipt no longer matches")

    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    if [row["step"] for row in history] != list(range(0, 40001, 1000)):
        raise ValueError("Incomplete prescribed native development history")
    for row in history:
        if set(row["native"]) != {str(index) for index in DEVELOPMENT}:
            raise ValueError("Native checkpoint monitoring used an unexpected cohort")
        np.testing.assert_allclose(row["native_mean"], mean(row["native"].values()), rtol=0, atol=1e-15)
    best = min(history, key=lambda row:row["native_mean"])
    if (best["step"],best["native_mean"]) != (summary["best_step"],summary["native_mean"]):
        raise ValueError("Checkpoint selection does not match the frozen native criterion")

    tape = read_fields(run / "paired_dynamics.npz", ("geometry_ids","physical_times","warm_seconds"))
    ids, times, durations = (tape[k] for k in ("geometry_ids","physical_times","warm_seconds"))
    if ids.shape != (40000,16) or times.shape != (40000,17) or durations.shape != (40000,):
        raise ValueError("Missing collocation or duration receipts")
    np.testing.assert_array_equal(np.unique(ids), np.arange(1024))
    if (np.any(times[:,0] != 0) or np.any(np.diff(times,axis=1) <= 0)
            or np.any(times[:,-1] > config["physical"]["terminal_time"])
            or np.any(~np.isfinite(durations)) or np.any(durations <= 0)):
        raise ValueError("Invalid cold-start sampler or timing receipt")

    selected = run / "best-native.eqx"
    endpoint = run / "model-final.eqx"
    plans = [dict(label="native-selected", step=best["step"], checkpoint=str(selected),
                  sha256=sha256(selected), native_monitor=best)]
    if best["step"] != summary["end_step"]:
        plans.append(dict(label="final-endpoint", step=summary["end_step"], checkpoint=str(endpoint),
                          sha256=sha256(endpoint), native_monitor=history[-1]))
    elif sha256(endpoint) != plans[0]["sha256"]:
        raise ValueError("Native-selected endpoint must match the final serialized weights")
    if best["step"] != 20000:
        half = run / "model-20000.eqx"
        plans.append(dict(label="half-budget", step=20000, checkpoint=str(half),
                          sha256=sha256(half), native_monitor=history[20]))
    freeze = dict(utc=datetime.now(timezone.utc).isoformat(), held_out=list(HELD_OUT),
                  selection="minimum mean native development error over 1024 and 1031",
                  plans=plans, initial=initialization, process=process)
    write_json(study / "fem-freeze.json", freeze)
    print(json.dumps(freeze, indent=2), flush=True)


def collect(study, previous, output):
    freeze_path = study / "fem-freeze.json"
    freeze = read_json(freeze_path)
    prior = read_json(previous)
    run = study / "cold-cartesian"
    history = read_json(run / "summary.json")
    if freeze["held_out"] != list(HELD_OUT) or prior["held_out"] != list(HELD_OUT):
        raise ValueError("Cold and warm evaluations must use the original six acceptance geometries")
    warm = {row["index"]:row for row in prior["cases"]}
    warm_folder = Path(prior["runs"]["long-cartesian"]["report"]).parent
    cases = {index:dict(index=index, compact_direct=warm[index]["compact_direct"],
                        warm_6000=warm[index]["selected-cartesian"],
                        warm_15000=warm[index]["long-cartesian"]) for index in HELD_OUT}
    comparisons = {}
    for plan in freeze["plans"]:
        label = plan["label"]
        report_path = study / label / "report.json"
        report = read_json(report_path)
        digest = sha256(Path(plan["checkpoint"]))
        if (digest != plan["sha256"] or report["checkpoint_sha256"] != digest
                or report["status"] != "passed" or report["indices"] != list(HELD_OUT)
                or [row["index"] for row in report["rows"]] != list(HELD_OUT)):
            raise ValueError(f"FEM audit does not match frozen model or cohort for {label}")
        for row in report["rows"]:
            index = row["index"]
            fields = read_fields(report_path.parent / f"prediction-{index}.npz",
                                 ("phi","fem","points","time","holes","volumes"))
            anchor = read_fields(warm_folder / f"prediction-{index}.npz",
                                 ("fem","points","time","holes","volumes"))
            reference = read_fields(Path(report["fem"]) / f"condition_{index}.npz",
                                    ("phi","points","time","holes","volumes"))
            for key in ("points","time","holes","volumes"):
                np.testing.assert_array_equal(fields[key],reference[key])
                np.testing.assert_array_equal(anchor[key],reference[key])
            np.testing.assert_array_equal(fields["fem"],reference["phi"])
            np.testing.assert_array_equal(anchor["fem"],reference["phi"])
            error = relative(fields["phi"],reference["phi"],np.ones(len(reference["points"])))
            np.testing.assert_allclose(error["by_time"],row["fem"]["by_time"],rtol=0,atol=1e-12)
            np.testing.assert_allclose(error["pooled"],row["fem"]["pooled"],rtol=0,atol=1e-12)
            np.testing.assert_allclose(row["direct_to_fem"]["pooled"], warm[index]["compact_direct"],rtol=0,atol=1e-12)
            cases[index][label] = dict(fem=error, regions=row["regions"],
                                      pino_to_native=row["pino_to_native_equal_query"],
                                      mass_drift=row["mass_drift"],
                                      max_saved_energy_increase=row["energy_max_increase"])
        scores = [case[label]["fem"]["pooled"] for case in cases.values()]
        comparisons[label] = dict(
            step=plan["step"], mean=mean(scores), worst=max(scores), below_five=sum(e < .05 for e in scores),
            report=str(report_path), checkpoint=plan["checkpoint"], sha256=digest,
            native_monitor=plan["native_monitor"],
            max_mass_drift=max(row["mass_drift"] for row in report["rows"]),
            max_saved_energy_increase=max(row["energy_max_increase"] for row in report["rows"]),
            device=report["device"],
        )
    checkpoint, endpoint = "native-selected", "final-endpoint"
    if endpoint not in comparisons:
        comparisons[endpoint] = comparisons[checkpoint]
        for case in cases.values():
            case[endpoint] = case[checkpoint]
    if "half-budget" not in comparisons:
        comparisons["half-budget"] = comparisons[checkpoint]
        for case in cases.values():
            case["half-budget"] = case[checkpoint]
    result = dict(status="passed", metric=prior["metric"], held_out=HELD_OUT,
                  development=DEVELOPMENT, graph=prior["compact_graph"],
                  warm_summary=str(previous), freeze=str(freeze_path), cold_wall_seconds=freeze["process"]["wall_seconds"],
                  training=history, initialization=freeze["initial"], checkpoints=comparisons,
                  cases=list(cases.values()))
    write_json(output, result)
    print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="step", required=True)
    stages.add_parser("freeze").add_argument("--study", type=Path, required=True)
    verify = stages.add_parser("verify")
    for name in ("study","previous","output"):
        verify.add_argument("--"+name,type=Path,required=True)
    options = parser.parse_args()
    if options.step == "freeze":
        lock(options.study)
    else:
        collect(options.study, options.previous, options.output)
