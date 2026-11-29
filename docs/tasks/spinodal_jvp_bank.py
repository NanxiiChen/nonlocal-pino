"""Prepare graph-only inputs for a matched continuous-time Spinodal PINO."""

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time

from ml_collections import ConfigDict
import numpy as np
from scipy import sparse

from docs.tasks.spinodal_cartesian_nonlocal import cartesian_quadrature,lattice_scale
from docs.tasks.spinodal_direct_solve import graph,read_fields,read_json
from examples.confined_ch2d.operator_problem import condition, fixed_initial


def extract_neighbors(A):
    off=(sparse.diags(A.diagonal())-A).tocsr()
    off.eliminate_zeros()
    if np.any(off.data<=0) or sparse.csgraph.connected_components(
            off,directed=False,return_labels=False)!=1:
        raise ValueError("Expected positive pairs and a connected graph")
    offsets=off.indptr
    degree=int(np.diff(offsets).max())
    n=A.shape[0]
    neighbors=np.broadcast_to(np.arange(n,dtype=np.int32)[:,None],(n,degree)).copy()
    coefficients=np.zeros((n,degree))
    for row, (begin,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True)):
        neighbors[row,:end-begin]=off.indices[begin:end]
        coefficients[row,:end-begin]=off.data[begin:end]
    return neighbors,coefficients


def one(job):
    cfg,native,spec,graph_settings,rec,out=job
    c=ConfigDict(cfg)
    index=rec["index"]
    holes=np.asarray(rec["holes"],dtype=float)
    if graph_settings["kind"]=="historical":
        raw=read_fields(native/rec["file"],("points","volumes","holes","neighbors","coefficients"))
        np.testing.assert_array_equal(raw["holes"],holes)
        points,volumes=raw["points"],raw["volumes"]
        nbr,coef=raw["neighbors"],raw["coefficients"]
    else:
        spacing,delta=graph_settings["spacing"],graph_settings["delta"]
        points,volumes=cartesian_quadrature(spec["geometry"],holes,spacing,graph_settings["order"])
        A,_,_=graph(points,volumes,holes,delta,True)
        nbr,coef=extract_neighbors(A*lattice_scale(delta,spacing))
    fixed=fixed_initial(points,c,xp=np)
    features,measure=condition(holes,c)
    file=out/f"case-{index}.npz"
    np.savez(file,points=points,volumes=volumes,neighbors=nbr.astype(np.int32),coefficients=coef,
             initial=fixed,condition=features,condition_weights=measure,holes=holes)
    return dict(index=index,nodes=len(points),degree=nbr.shape[1],file=file.name,source=rec["file"])


def run(args):
    bank=read_json(args.source/"manifest.json")
    cfg=read_json(args.config)
    if bank["status"]!="passed" or bank["specification"]["physical"]!=cfg["physical"]:
        raise ValueError("Graph-only bank must preserve the published physical specification")
    ntrain=len(bank["train_indices"])
    if args.train_count>ntrain or args.train_count<4:
        raise ValueError("Select a valid size from the declared 1024 training geometries")
    if args.kind=="cartesian":
        if not args.spacing or not args.delta or not args.order:
            raise ValueError("Explicit Cartesian graph settings required")
        settings=dict(kind=args.kind,spacing=args.spacing,delta=args.delta,order=args.order)
    else:
        settings=dict(kind=args.kind,delta=bank["specification"]["nl"]["delta"])
    args.output.mkdir(parents=True,exist_ok=False)
    indices=bank["train_indices"][:args.train_count]+bank["test_indices"]
    records=[bank["conditions"][i] for i in indices]
    if [r["index"] for r in records]!=indices:
        raise ValueError("Geometry source ordering changed")
    start=time.perf_counter()
    kwargs=dict(graph=settings,source=str(args.source),specification=bank["specification"],
                config_source=str(args.config),train=indices[:-8],eval=indices[-8:],
                training_fields=["geometry","graph","initial"],evolved_fields_read=False)
    (args.output/"request.json").write_text(json.dumps(kwargs,indent=2)+"\n")
    collected={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(one,(cfg,args.source,bank["specification"],settings,rec,args.output))
                 for rec in records]
        for j,future in enumerate(as_completed(futures),1):
            result=future.result()
            collected[result["index"]]=result
            if j==1 or j%32==0 or j==len(records):
                print(dict(cases=j,total=len(records),seconds=time.perf_counter()-start),flush=True)
    manifest=dict(kwargs,status="passed",records=[collected[i] for i in indices],
                  seconds=time.perf_counter()-start)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","config","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--kind",required=True,choices=("historical","cartesian"))
    for key in ("delta","spacing"):
        parser.add_argument("--"+key,type=float)
    parser.add_argument("--order",type=int)
    parser.add_argument("--train-count",type=int,required=True)
    parser.add_argument("--workers",type=int,required=True)
    run(parser.parse_args())
