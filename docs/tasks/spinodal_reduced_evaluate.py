"""Prepare independent native inputs and audit trained PINO against sealed FEM fields."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from docs.tasks.spinodal_direct_analysis import clearances, project, reconstruction, regions, relative
from docs.tasks.spinodal_direct_solve import max_abs, read_fields, read_json
from docs.tasks.spinodal_reduced_bank import build_case


def prepare(args):
    bank = read_json(args.bank/"manifest.json")
    native = read_json(Path(bank["geometry_source"])/"manifest.json")
    if not args.indices or not set(args.indices).issubset(native["test_indices"]):
        raise ValueError("Expected unique published evaluation IDs")
    if set(args.indices).intersection(bank["source_training_cases"]):
        raise ValueError("Training geometry in independent evaluation")
    args.output.mkdir(parents=True,exist_ok=False)
    jobs = [(bank["specification"],index,np.asarray(native["conditions"][index]["holes"]),
             bank["parameters"],args.output/f"case_{index}.npz","evaluation") for index in args.indices]
    begin = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(build_case,jobs))
    evaluation = dict(status="passed", bank=str(args.bank), parameters=bank["parameters"],
                      records=records, preparation_seconds=time.perf_counter()-begin,
                      fem_fields_used=False)
    (args.output/"manifest.json").write_text(json.dumps(evaluation,indent=2,allow_nan=False)+"\n")


def evaluate(args):
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from docs.tasks.spinodal_reduced_train import BANK_FIELDS, model_for, predict

    metadata = read_json(args.run/"config.json")
    bank = read_json(Path(metadata["args"]["bank"])/"manifest.json")
    eval_manifest = read_json(args.inputs/"manifest.json")
    local_manifest = read_json(args.fem/"manifest.json")
    if (metadata["fem_fields_used"] or eval_manifest["fem_fields_used"]
            or eval_manifest["parameters"] != bank["parameters"]
            or bank["specification"] != local_manifest["specification"]):
        raise ValueError("Audit requires a pure nonlocal bank and frozen matching geometry specification")
    eligible = {row["index"] for row in eval_manifest["records"] if row["role"]!="train"}
    if not set(args.indices).issubset(eligible) or set(args.indices).intersection(metadata["train_native_cases"]):
        raise ValueError("Training data cannot enter independent FEM scoring")
    model = model_for(metadata["dictionary_count"],SimpleNamespace(**metadata["args"]))
    model = eqx.tree_deserialise_leaves(args.checkpoint,model)
    frequencies = jnp.arange(1,metadata["args"]["time_frequencies"]+1,dtype=jnp.float32)
    offset, scale = jnp.asarray(metadata["condition_offset"]), jnp.asarray(metadata["condition_scale"])
    epoch = metadata["physical"][-1]
    predict_fn = eqx.filter_jit(lambda data, query: predict(model,data,query,frequencies,epoch,offset,scale))
    rows = []
    args.output.mkdir(parents=True,exist_ok=False)
    for index in args.indices:
        data = read_fields(args.inputs/f"case_{index}.npz",("U","volumes","points","holes","time",*BANK_FIELDS))
        fem = read_fields(args.fem/f"condition_{index}.npz",("points","volumes","holes","time","phi"))
        np.testing.assert_array_equal(data["holes"],fem["holes"])
        t = fem["time"]
        idx = np.searchsorted(data["time"],t)
        np.testing.assert_array_equal(t,data["time"][idx])
        model_data = {key:jnp.asarray(data[key]) for key in BANK_FIELDS if key!="native_coefficients"}
        clocks = jnp.asarray(t,dtype=jnp.float32)
        before = time.perf_counter()
        predicted_coefficients = np.asarray(predict_fn(model_data,clocks),dtype=float)
        call_seconds = time.perf_counter()-before
        before = time.perf_counter()
        predicted = float(data["mean"])+predicted_coefficients@data["U"].astype(float).T
        decode_seconds = time.perf_counter()-before
        native = float(data["mean"])+data["native_coefficients"][idx].astype(float)@data["U"].astype(float).T
        mass_drift = max_abs((predicted-predicted[:1])@data["volumes"])
        maps = reconstruction(data["points"],fem["points"],data["holes"])
        phi = project(predicted,maps)
        projected_native = project(native,maps)
        masks = regions(*clearances(fem["points"],fem["holes"],bank["specification"]["geometry"]))
        equal = relative(phi,fem["phi"],np.ones(len(fem["points"])))
        equal_native = relative(projected_native,fem["phi"],np.ones(len(fem["points"])))
        equal_fit = relative(phi,projected_native,np.ones(len(fem["points"])))
        area = {name:relative(phi[:,mask],fem["phi"][:,mask],fem["volumes"][mask])
                for name,mask in masks.items()}
        row = dict(index=index,fem_equal_node=equal,native_to_fem=equal_native,pino_to_native=equal_fit,
                   fem_area=area,mass_drift=mass_drift,modal_call_seconds=call_seconds,
                   reconstruction_seconds=decode_seconds)
        rows.append(row)
        np.savez_compressed(args.output/f"prediction_{index}.npz",time=t,points=fem["points"],phi=phi,
                            phi_fem=fem["phi"],volumes=fem["volumes"],holes=fem["holes"])
        print(index, 100*equal["pooled"],100*equal_native["pooled"],100*equal_fit["pooled"],flush=True)
    report = dict(status="passed",run=str(args.run),checkpoint=str(args.checkpoint),
        local_reference=str(args.fem),rows=rows,mean=float(np.mean([r["fem_equal_node"]["pooled"] for r in rows])),
        worst=max(r["fem_equal_node"]["pooled"] for r in rows),device=str(jax.devices()[0]))
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("mean",report["mean"],"worst",report["worst"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_subparsers(dest="action",required=True)
    generate=mode.add_parser("prepare")
    for key in ("bank","output"):
        generate.add_argument("--"+key,type=Path,required=True)
    generate.add_argument("--workers",type=int,required=True)
    generate.add_argument("--indices",nargs="+",type=int,required=True)
    compare=mode.add_parser("evaluate")
    for key in ("run","checkpoint","inputs","fem","output"):
        compare.add_argument("--"+key,type=Path,required=True)
    compare.add_argument("--indices",nargs="+",type=int,required=True)
    arguments=parser.parse_args()
    if arguments.action=="prepare":
        prepare(arguments)
    else:
        evaluate(arguments)
