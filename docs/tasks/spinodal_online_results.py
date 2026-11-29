"""Verify and freeze the two-stage rolling cold-start Spinodal experiment."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from docs.tasks.spinodal_direct_analysis import DEVELOPMENT, HELD_OUT, relative
from docs.tasks.spinodal_direct_solve import read_fields, read_json, sha256
from examples.confined_ch2d.operator_online import pool_identities, refresh_count, sample_geometry
from ml_collections import ConfigDict
from docs.tasks.spinodal_online_validation import VALIDATION_DRAWS


def write(path, data):
    with path.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")


def verify_stage(run):
    meta=read_json(run/"config.json")
    summary=read_json(run/"summary.json")
    config=ConfigDict(read_json(Path(meta["config_source"])))
    if (summary["status"]!="passed" or meta["training_labels"] or meta["fem_fields_read"]
            or meta["derivative"]!="continuous-time JAX JVP" or meta["geometry_pool"]!="asynchronous rolling geometry pool"):
        raise ValueError(f"Pure rolling JVP required at {run}")
    steps=summary["end_step"]-meta["start_step"]
    if steps!=meta["steps"]:
        raise ValueError(f"Unfinished rolling schedule at {run}")
    draws=read_fields(run/"paired_dynamics.npz",("geometry_ids","geometry_draw_ids","physical_times"))
    if draws["geometry_ids"].shape!=(steps,16) or draws["physical_times"].shape!=(steps,17):
        raise ValueError(f"Incomplete physical draw ledger at {run}")
    slots=draws["geometry_ids"]
    if np.any(slots<0) or np.any(slots>=1024) or not np.isfinite(draws["physical_times"]).all():
        raise ValueError("Training draws must stay in the 1024-slot training pool")
    count=refresh_count(meta["start_step"],config)
    identities=pool_identities(count,1024,config.operator.online.refresh_size)
    events=[json.loads(line) for line in (run/"online_refresh.jsonl").read_text().splitlines()]
    expected_steps=list(range(meta["start_step"]+1,summary["end_step"]+1,config.operator.online.refresh_every))
    if [event["step"] for event in events]!=expected_steps:
        raise ValueError("Online refresh did not follow the prescribed global clock")
    records=[json.loads(line) for line in (run/"online_inputs.jsonl").read_text().splitlines()]
    expected_ids=np.arange(count*32,(count+len(events))*32)
    np.testing.assert_array_equal([row["draw_id"] for row in records],expected_ids)
    for row in records:
        np.testing.assert_array_equal(row["holes"],sample_geometry(config,row["draw_id"]))
        if row["pde_solves"] or row["fem_solves"]:
            raise ValueError("Rolling producers may build only known inputs")
    event_lookup={event["step"]:event for event in events}
    for offset,step in enumerate(range(meta["start_step"]+1,summary["end_step"]+1)):
        if step in event_lookup:
            event=event_lookup[step]
            expected_count=refresh_count(step,config)
            np.testing.assert_array_equal(event["slots"],((expected_count-1)*32+np.arange(32))%1024)
            np.testing.assert_array_equal(event["draw_ids"],np.arange((expected_count-1)*32,expected_count*32))
            identities[np.asarray(event["slots"])]=event["draw_ids"]
        np.testing.assert_array_equal(draws["geometry_draw_ids"][offset],identities[slots[offset]])
    history=[json.loads(line) for line in (run/"history.jsonl").read_text().splitlines()]
    if any(set(row["native"])!={str(i) for i in DEVELOPMENT} for row in history):
        raise ValueError("Progress history must contain exactly the two fixed native monitors")
    best=min(history,key=lambda row:row["native_mean"])
    if (best["step"],best["native_mean"])!=(summary["best_step"],summary["native_mean"]):
        raise ValueError("Native-only checkpoint selection receipt disagrees")
    return meta,summary,draws,best


def freeze(root):
    plan=read_json(root/"budget.json")
    first,a,draws_coarse,_=verify_stage(root/"coarse")
    second,b,draws_fine,best=verify_stage(root/"fine")
    for field in ("physical","derivative","original_batch","original_times","loss_metric"):
        if first[field]!=second[field]:
            raise ValueError(f"Graph transition changed {field}")
    configs=[read_json(Path(meta["config_source"])) for meta in (first,second)]
    if configs[0]["arch"]!=configs[1]["arch"] or configs[0]["arch"]["width"]!=plan["width"]:
        raise ValueError("The network architecture changed during the graph transition")
    if first["initialization"]["mode"]!="fresh" or first["start_step"]!=0:
        raise ValueError("Coarse stage must start with random weights and fresh SOAP state")
    if first["source_model"] is not None or first["source_optimizer"] is not None:
        raise ValueError("The cold stage cannot load prior weights or SOAP state")
    for role in ("model","optimizer"):
        if sha256(Path(first["initialization"][role]))!=first["initialization"][f"{role}_sha256"]:
            raise ValueError("Initial serialized model or optimizer was modified")
        if second[f"source_{role}_hash"]!=sha256(root/"coarse"/f"{role}-final.eqx"):
            raise ValueError("The fine stage must inherit the exact coarse model and optimizer")
    if second["start_step"]!=a["end_step"]:
        raise ValueError("The graph transition changed the optimizer clock")
    coarse_state=read_json(root/"coarse"/f"online_pool_{a['end_step']:06d}.json")
    restored=read_json(root/"fine"/"online_restored_inputs.json")
    np.testing.assert_array_equal(coarse_state["draw_ids"],restored["draw_ids"])
    coarse_rows=[json.loads(line) for line in (root/"coarse"/"online_inputs.jsonl").read_text().splitlines()]
    originals={row["draw_id"]:row for row in coarse_rows}
    if len(restored["records"])!=1024:
        raise ValueError("All active geometries must be regenerated for the fine graph")
    for row in restored["records"]:
        original=originals[row["draw_id"]]
        np.testing.assert_array_equal(row["holes"],original["holes"])
        np.testing.assert_allclose(row["area"],original["area"],rtol=0,atol=1e-8)
        if row["graph"]!=second["graph"]:
            raise ValueError("Restored geometry retained the coarse graph")
    final=root/"fine"
    all_draws=[draws_coarse["geometry_draw_ids"].ravel(),draws_fine["geometry_draw_ids"].ravel()]
    extension=read_json(root/"extension-plan.json")
    selected=final
    extension_summary=None
    if extension["additional_steps"]>0:
        following=root/"fine-extension"
        extra,extension_summary,draws_extra,extra_best=verify_stage(following)
        if extra["start_step"]!=b["end_step"] or extra["graph"]!=second["graph"]:
            raise ValueError("The extension changed graph or sampling clock")
        for field in ("physical","derivative","original_batch","original_times","loss_metric","microbatch"):
            if extra[field]!=second[field]:
                raise ValueError(f"The extension changed {field}")
        for role in ("model","optimizer"):
            if extra[f"source_{role}_hash"]!=sha256(final/f"{role}-final.eqx"):
                raise ValueError("The extension did not restore its exact predecessor state")
        extension_restore=read_json(following/"online_restored_inputs.json")
        previous=read_json(final/f"online_pool_{b['end_step']:06d}.json")
        np.testing.assert_array_equal(extension_restore["draw_ids"],previous["draw_ids"])
        if extra_best["native_mean"]<best["native_mean"]:
            selected,best=following,extra_best
        all_draws.append(draws_extra["geometry_draw_ids"].ravel())
        final=following
    ending=extension_summary["end_step"] if extension_summary else b["end_step"]
    validation=read_json(root/"native-validation-checkpoints.json")
    expected_validation=[*DEVELOPMENT,*VALIDATION_DRAWS]
    if validation["status"]!="passed" or validation["validation_indices"]!=expected_validation:
        raise ValueError("Require the fixed 34-geometry native validation cohort")
    native_manifest=read_json(root/"native-validation/manifest.json")
    trained_holes={tuple(np.asarray(row["holes"]).ravel()) for row in coarse_rows}
    for label in ("fine","fine-extension"):
        path=root/label/"online_inputs.jsonl"
        if path.is_file():
            trained_holes.update(tuple(np.asarray(json.loads(line)["holes"]).ravel()) for line in path.read_text().splitlines())
    initial_manifest=read_json(Path(first["bank"])/"manifest.json")
    for index in initial_manifest["train"]:
        holes=read_fields(Path(first["bank"])/f"case-{index}.npz",("holes",))["holes"]
        trained_holes.add(tuple(holes.ravel()))
    for row in native_manifest["cases"]:
        file=root/"native-validation"/row["file"]
        if sha256(file)!=row["sha256"] or tuple(np.asarray(row["holes"]).ravel()) in trained_holes:
            raise ValueError("Independent native validation source was altered or entered training")
    picked=validation["selected"]
    fine_run=root/"fine"
    fine_reference=Path("reports/spinodal-spatial-only-bdf-20261123/compact-full")
    entries=[("native-selected",Path(picked["checkpoint"]),picked["step"],fine_run,fine_reference),
             ("final-endpoint",final/"model-final.eqx",ending,fine_run,fine_reference),
             ("coarse-as-trained",root/"coarse/model-final.eqx",a["end_step"],root/"coarse",root/"coarse-full")]
    if sha256(selected/"best-native.eqx") not in (picked["sha256"],sha256(final/"model-final.eqx")):
        entries.append(("two-monitor-selected",selected/"best-native.eqx",best["step"],fine_run,fine_reference))
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),heldout=list(HELD_OUT),
                 selection="Minimum mean native BDF phase error on 34 fixed validation geometries",
                 validation=validation,
                 plans=[dict(label=label,checkpoint=str(path),sha256=sha256(path),step=step,
                             run=str(run),native_reference=str(reference))
                        for label,path,step,run,reference in entries],
                 plan=plan,extension=extension,coarse=a,fine=b,fine_extension=extension_summary,
                 actual_unique_draws=int(np.unique(np.concatenate(all_draws)).size),
                 resumed_same_geometries=len(restored["records"]))
    write(root/"fem-freeze.json",receipt)
    print(json.dumps(receipt,indent=2),flush=True)


def verify(root, output):
    frozen=read_json(root/"fem-freeze.json")
    cold=read_json(Path("artifacts/spinodal_compact_cold_jvp_results.json"))
    warm=read_json(Path("artifacts/spinodal_jvp_spatial_only_results.json"))
    base={row["index"]:row for row in cold["cases"]}
    warm_cases={row["index"]:row for row in warm["cases"]}
    cases={i:dict(index=i,cold_fixed=base[i]["final-endpoint"]["fem"]["pooled"],
                  warm=warm_cases[i]["long-cartesian"],direct=base[i]["compact_direct"]) for i in HELD_OUT}
    endpoints={}
    for entry in frozen["plans"]:
        label=entry["label"]
        report_path=root/label/"report.json"
        report=read_json(report_path)
        if (report["status"]!="passed" or report["checkpoint_sha256"]!=entry["sha256"]
                or sha256(Path(entry["checkpoint"]))!=entry["sha256"]
                or report["indices"]!=list(HELD_OUT)):
            raise ValueError("FEM audit differs from the frozen model or held-out cohort")
        for row in report["rows"]:
            index=row["index"]
            field=read_fields(report_path.parent/f"prediction-{index}.npz",("phi","fem","points","time","holes","volumes"))
            reference=read_fields(Path(report["fem"])/f"condition_{index}.npz",("phi","points","time","holes","volumes"))
            for key in ("points","time","holes","volumes"):
                np.testing.assert_array_equal(field[key],reference[key])
            np.testing.assert_array_equal(field["fem"],reference["phi"])
            error=relative(field["phi"],reference["phi"],np.ones(len(reference["points"])))
            np.testing.assert_allclose(error["pooled"],row["fem"]["pooled"],rtol=0,atol=1e-12)
            np.testing.assert_allclose(error["by_time"],row["fem"]["by_time"],rtol=0,atol=1e-12)
            cases[index][label]=dict(error=error,native_fit=row["pino_to_native_equal_query"],
                                    direct_error=row["direct_to_fem"],regions=row["regions"])
        scores=[row["fem"]["pooled"] for row in report["rows"]]
        endpoints[label]=dict(mean=float(np.mean(scores)),worst=max(scores),below_five=sum(e<.05 for e in scores),
                              step=entry["step"],checkpoint=entry["checkpoint"],sha256=entry["sha256"],
                              max_mass_drift=max(row["mass_drift"] for row in report["rows"]),
                              max_saved_energy_increase=max(row["energy_max_increase"] for row in report["rows"]),
                              report=str(report_path))
    result=dict(status="passed",metric=warm["metric"],coarse_graph=read_json(root/"coarse/config.json")["graph"],
                fine_graph=read_json(root/"fine/config.json")["graph"],freeze=str(root/"fem-freeze.json"),
                configuration=read_json(root/"fine/physics-config.json"),
                source_hashes=read_json(root/"training-source-hashes.json"),
                initialization_audit=read_json(root/"initialization-independent-check.json"),
                budget=frozen["plan"],extension=frozen["extension"],training=read_json(root/"qualified-process.json"),
                development=tuple(frozen["validation"]["validation_indices"]),monitors=DEVELOPMENT,
                native_validation=frozen["validation"],heldout=HELD_OUT,endpoints=endpoints,cases=list(cases.values()),
                accuracy_target=dict(threshold=.05,scope="Every one of the six FEM acceptance geometries",
                                     native_selected_meets_target=endpoints["native-selected"]["below_five"]==len(HELD_OUT)),
                rolling_unique_inputs=frozen["actual_unique_draws"],geometry_transfers=frozen["resumed_same_geometries"],
                resource=dict(coarse=frozen["coarse"],fine=frozen["fine"],fine_extension=frozen["fine_extension"]))
    write(output,result)
    print(json.dumps(endpoints,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","verify"))
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    options=parser.parse_args()
    if options.action=="freeze":
        freeze(options.study)
    else:
        if options.output is None:
            parser.error("Verification requires an explicit output JSON path")
        verify(options.study,options.output)
