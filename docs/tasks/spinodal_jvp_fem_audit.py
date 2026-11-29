"""Score a frozen continuous-time JVP PINO at the independent FEM's physical queries."""

import argparse
import json
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np

from docs.tasks.spinodal_direct_analysis import clearances, project, reconstruction, regions, relative
from docs.tasks.spinodal_direct_solve import read_fields, read_json, sha256
from docs.tasks.spinodal_jvp_train import PAYLOAD
from examples.confined_ch2d.operator_training import build_network, fields, query_phase


def evaluate(args):
    meta=read_json(args.run/"config.json")
    bank_root=Path(meta["bank"])
    bank=read_json(bank_root/"manifest.json")
    fem_manifest=read_json(args.fem/"manifest.json")
    if (bank["specification"]!=fem_manifest["specification"] or meta["training_labels"]
            or meta["fem_fields_read"] or meta["derivative"]!="continuous-time JAX JVP"):
        raise ValueError("Evaluation must point to the pure-physics JVP and matching FEM cohort")
    if not set(args.indices).issubset(bank["eval"]) or set(args.indices).intersection(bank["train"]):
        raise ValueError("Held-out geometries only for the FEM audit")
    jax.config.update("jax_enable_x64",True)
    jax.config.update("jax_default_matmul_precision","highest")
    c=ConfigDict(read_json(Path(meta["config_source"])))
    keys=jax.random.split(jax.random.key(c.train.seed),3)
    model=eqx.tree_deserialise_leaves(args.checkpoint,build_network(c,keys[0]))
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    nmax=max(row["nodes"] for row in bank["records"])
    kmax=max(row["degree"] for row in bank["records"])
    fem_sizes={row["index"]:len(read_fields(args.fem/row["file"],("points",))["points"])
               for row in fem_manifest["cases"] if row["index"] in args.indices}
    nqmax=max(fem_sizes.values())
    conserved=eqx.filter_jit(lambda data,t:fields(model,data,t,c)[...,0])
    projected=eqx.filter_jit(lambda data,q,t:query_phase(model,data,q,t,c))
    for index in args.indices:
        match=next(r for r in fem_manifest["cases"] if r["index"]==index and r["status"]=="passed")
        case=read_fields(bank_root/f"case-{index}.npz",(*PAYLOAD,"holes"))
        local=read_fields(args.fem/match["file"],("phi","time","points","volumes","holes"))
        native_path=args.native_reference/str(index)/"fields.npz"
        native=read_fields(native_path,("phi","time","points","volumes","holes"))
        for key in ("points","volumes","holes"):
            np.testing.assert_array_equal(native[key],case[key])
        for key in ("time","holes"):
            np.testing.assert_array_equal(native[key],local[key])
        n,k=case["neighbors"].shape
        nb=np.broadcast_to(np.arange(nmax,dtype=np.int32)[:,None],(nmax,kmax)).copy()
        nb[:n,:k]=case["neighbors"]
        padded=dict(neighbors=nb,points=np.pad(case["points"],((0,nmax-n),(0,0))),
            volumes=np.pad(case["volumes"],(0,nmax-n)),initial=np.pad(case["initial"],(0,nmax-n)),
            coefficients=np.pad(case["coefficients"],((0,nmax-n),(0,kmax-k))),
            condition=case["condition"],condition_weights=case["condition_weights"])
        data={key:jnp.asarray(v,dtype=jnp.int32 if key=="neighbors" else jnp.float32)
              for key,v in padded.items()}
        nq=len(local["points"])
        query=jnp.asarray(np.pad(local["points"],((0,nqmax-nq),(0,0)),mode="edge"),dtype=jnp.float32)
        clocks=jnp.asarray(local["time"],dtype=jnp.float32)
        start=time.perf_counter()
        trajectory=np.asarray(projected(data,query,clocks))[:,:nq]
        infer_seconds=time.perf_counter()-start
        warm=[]
        for _ in range(5):
            tick=time.perf_counter()
            projected(data,query,clocks).block_until_ready()
            warm.append(time.perf_counter()-tick)
        grid=np.asarray(conserved(data,clocks),dtype=np.float64)[:,:n]
        mass=np.max(np.abs((grid-grid[:1])@case["volumes"]))
        if mass > 2e-6:
            raise ValueError(f"Projected model failed area-weighted mass in {index}: {mass}")
        differences=grid[:,:,None]-grid[:,case["neighbors"]]
        graph_phase=np.einsum("tnk,nk->tn",differences,case["coefficients"])
        energy_density=.25*c.physical.beta*(grid**2-1)**2+.5*c.physical.epsilon**2*grid*graph_phase
        energy=energy_density@case["volumes"]
        transferred=project(native["phi"],reconstruction(native["points"],local["points"],local["holes"]))
        masks=regions(*clearances(local["points"],local["holes"],bank["specification"]["geometry"]))
        e=relative(trajectory,local["phi"],np.ones(len(local["points"])))
        row=dict(index=index,fem=e,regions={name:relative(trajectory[:,mask],local["phi"][:,mask],
                     local["volumes"][mask]) for name,mask in masks.items()},
                 direct_to_fem=relative(transferred,local["phi"],np.ones(len(local["points"]))),
                 pino_to_native_area=relative(grid,native["phi"],native["volumes"])["pooled"],
                 pino_to_native_equal_query=relative(trajectory,transferred,np.ones(len(local["points"])))["pooled"],
                 native_field_path=str(native_path),mass_drift=float(mass),graph_energy=energy.tolist(),
                 energy_max_increase=max(0.,float(np.diff(energy).max())),
                 first_query_seconds=infer_seconds,warm_query_seconds=float(np.median(warm)))
        rows.append(row)
        np.savez_compressed(args.output/f"prediction-{index}.npz",phi=trajectory,fem=local["phi"],
                            time=local["time"],points=local["points"],holes=local["holes"],
                            volumes=local["volumes"])
        print(index,100*e["pooled"],100*row["direct_to_fem"]["pooled"],
              100*row["pino_to_native_equal_query"],flush=True)
    result=dict(status="passed",run=str(args.run),checkpoint=str(args.checkpoint),indices=args.indices,
                checkpoint_sha256=sha256(args.checkpoint),fem=str(args.fem),rows=rows,
                mean=float(np.mean([r["fem"]["pooled"] for r in rows])),
                worst=max(r["fem"]["pooled"] for r in rows),
                all_below_five=all(r["fem"]["pooled"]<.05 for r in rows),
                device=jax.devices()[0].device_kind,network="original continuous-time JVP PINO")
    (args.output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:result[k] for k in ("mean","worst","all_below_five")},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("run","checkpoint","fem","native-reference","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--indices",nargs="+",type=int,required=True)
    evaluate(parser.parse_args())
