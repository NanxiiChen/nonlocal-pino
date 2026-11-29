"""Independently audit learned and unlearned pure nonlocal time steppers."""

import argparse
import json
from pathlib import Path
from statistics import median
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from docs.tasks.spinodal_direct_analysis import clearances, project, reconstruction, regions, relative
from docs.tasks.spinodal_direct_solve import max_abs, read_fields, read_json
from docs.tasks.spinodal_etd_pino import model_for, propagate


def evaluate(args):
    config = read_json(args.run/"config.json")
    train_bank = read_json(Path(config["native_bank"])/"manifest.json")
    independent = read_json(args.inputs/"manifest.json")
    fem_bank = read_json(args.fem/"manifest.json")
    if (config["fem_fields_used"] or independent["fem_fields_used"]
            or train_bank["parameters"] != independent["parameters"]
            or train_bank["specification"] != fem_bank["specification"]):
        raise ValueError("Incompatible evaluation source or training data scope")
    if (not set(args.indices).issubset({row["index"] for row in independent["records"] if row["role"]!="train"})
            or set(args.indices).intersection(config["native_training_indices"])):
        raise ValueError("Evaluation cohort must be separate from training")
    controls = [(args.indices,"learned",config["steps_per_case"],True),
                (args.indices,"matched_etd2",config["steps_per_case"],False),
                (args.indices,"fine_etd2",train_bank["parameters"]["snapshots"]-1,False)]
    fem_records = {row["index"]:row for row in fem_bank["cases"] if row["status"]=="passed"}
    model = model_for(config["args"]["width"],config["args"]["depth"],config["args"]["seed"])
    model = eqx.tree_deserialise_leaves(args.checkpoint,model)
    p = config["physics"]
    terminal = p["terminal_time"]
    data_names = ("U","points","volumes","mean","a0","eigenvalues","native_coefficients","time","holes")
    data = {index:read_fields(args.inputs/f"case_{index}.npz",data_names) for index in args.indices}
    max_nodes = max(len(case["volumes"]) for case in data.values())
    args.output.mkdir(parents=True,exist_ok=False)
    rows = {}
    before = time.perf_counter()

    @eqx.filter_jit
    def infer(model,case,steps,learned,saved_slots):
        modal = propagate(model,case,p,terminal/steps,steps,learned)
        physical = case["mean"]+jnp.dot(modal[saved_slots],case["U"].T,precision=jax.lax.Precision.HIGHEST)
        return modal,physical

    for ids, label, steps, learned in controls:
        compiled = False
        for index in ids:
            case = data[index]
            n = len(case["points"])
            packed = {key:jnp.asarray(case[key]) for key in ("mean","a0","eigenvalues")}
            packed["U"] = jnp.asarray(np.pad(case["U"],((0,max_nodes-n),(0,0))))
            packed["volumes"] = jnp.asarray(np.pad(case["volumes"],(0,max_nodes-n)))
            fem = read_fields(args.fem/fem_records[index]["file"],("phi","points","holes","volumes","time"))
            np.testing.assert_array_equal(fem["holes"],case["holes"])
            saved_slots = np.rint(fem["time"]*steps/terminal).astype(int)
            native_slots = np.rint(fem["time"]*(len(case["time"])-1)/terminal).astype(int)
            np.testing.assert_allclose(saved_slots*terminal/steps,fem["time"],atol=1e-12,rtol=0)
            np.testing.assert_array_equal(case["time"][native_slots],fem["time"])
            device_slots = jnp.asarray(saved_slots,dtype=jnp.int32)
            start = time.perf_counter()
            modal, physical = infer(model,packed,steps,learned,device_slots)
            physical.block_until_ready()
            first = time.perf_counter()-start if not compiled else None
            compiled = True
            clocks = []
            for _ in range(args.timing_repeats):
                start = time.perf_counter()
                modal, physical = infer(model,packed,steps,learned,device_slots)
                physical.block_until_ready()
                clocks.append(time.perf_counter()-start)
            physical = np.asarray(physical[:,:n],dtype=float)
            modal = np.asarray(modal,dtype=float)
            remap = reconstruction(case["points"],fem["points"],case["holes"])
            evaluated = project(physical,remap)
            native = float(case["mean"])+case["native_coefficients"][native_slots].astype(float)@case["U"].astype(float).T
            native = project(native,remap)
            masks = regions(*clearances(fem["points"],fem["holes"],train_bank["specification"]["geometry"]))
            equal_weights = np.ones(len(fem["points"]))
            full_state = float(case["mean"])+modal@case["U"].astype(float).T
            energy = .25*p["beta"]*((full_state**2-1)**2@case["volumes"])+(
                     .5*p["epsilon"]**2*(modal**2@case["eigenvalues"]))
            record = dict(index=index, steps=steps, delta_t=terminal/steps, device=str(jax.devices()[0]),
                fem_relative=relative(evaluated,fem["phi"],equal_weights),
                native_to_fem=relative(native,fem["phi"],equal_weights),
                prediction_to_native=relative(evaluated,native,equal_weights),
                regions={key:relative(evaluated[:,mask],fem["phi"][:,mask],fem["volumes"][mask])
                         for key,mask in masks.items()},
                warm_seconds=median(clocks),cold_first_seconds=first,
                mass_drift=max(max_abs((physical-physical[:1])@case["volumes"]),
                               max_abs((full_state-full_state[:1])@case["volumes"])),
                maximum_energy_increase=max(0.,float(np.diff(energy).max())))
            if record["mass_drift"] > 2e-7 or record["maximum_energy_increase"]>1e-7:
                raise ValueError(f"Physical invariant gate failed in {label}/{index}, mass={record['mass_drift']:.3e}, energy={record['maximum_energy_increase']:.3e}")
            rows.setdefault(label,[]).append(record)
            np.savez_compressed(args.output/f"{label}_{index}.npz",phi=evaluated,local_fem=fem["phi"],
                                native_phi=native,time=fem["time"],points=fem["points"],
                                volumes=fem["volumes"],holes=fem["holes"],graph_energy=energy)
            print(label,index,100*record["fem_relative"]["pooled"],
                  100*record["prediction_to_native"]["pooled"],record["warm_seconds"],flush=True)
    summary = {label:dict(
        mean=float(np.mean([row["fem_relative"]["pooled"] for row in result])),
        worst=max(row["fem_relative"]["pooled"] for row in result),
        warm_median_seconds=median(row["warm_seconds"] for row in result))
        for label,result in rows.items()}
    report = dict(status="passed",run=str(args.run),checkpoint=str(args.checkpoint),inputs=str(args.inputs),
        local_fem=str(args.fem),indices=args.indices,parameters=train_bank["parameters"],
        rows=rows,summary=summary,evaluation_seconds=time.perf_counter()-before,
        timed_outputs="All modal steps with five common physical snapshots on device")
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run","checkpoint","inputs","fem","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--indices",nargs="+",type=int,required=True)
    parser.add_argument("--timing-repeats",type=int,required=True)
    evaluate(parser.parse_args())
