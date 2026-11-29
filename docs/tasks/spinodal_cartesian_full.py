"""Independently time-integrate the full normalized Cartesian phase graph."""

import argparse
import json
from pathlib import Path
import time

from ml_collections import ConfigDict
import numpy as np

from docs.tasks.spinodal_cartesian_nonlocal import cartesian_quadrature, lattice_scale
from docs.tasks.spinodal_direct_solve import assert_same_graph, graph, max_abs, read_fields, read_json
from examples.confined_ch2d.native_reference import native, native_matrix


def run(args):
    start = time.perf_counter()
    bank = read_json(args.native / "manifest.json")
    record = bank["conditions"][args.index]
    spec = bank["specification"]
    if bank["status"] != "passed" or record["index"] != args.index:
        raise ValueError("Native geometry provenance is inconsistent")
    data = read_fields(args.native/record["file"],("holes","time"))
    c = ConfigDict(spec)
    c.geometry.holes = data["holes"].tolist()
    c.nl.delta = args.delta
    points, volumes = cartesian_quadrature(spec["geometry"],data["holes"],args.spacing,args.order)
    A,_,_ = graph(points,volumes,data["holes"],args.delta,True)
    scale = lattice_scale(args.delta,args.spacing)
    args.output.mkdir(parents=True,exist_ok=False)
    if args.audit_ordered:
        assert_same_graph(A,native_matrix(points,volumes,c))
    print(args.index,"nodes",len(points),"nonzero",A.nnz,"time integration started",flush=True)
    solution = native(c,points,volumes,A*scale,args.max_step,args.rtol)
    drift = max_abs(solution["mass"]-solution["mass"][0])
    energy_increase = max(0.,float(np.diff(solution["energy"]).max()))
    if max(drift,energy_increase) > 1e-9:
        raise ValueError("Full Cartesian trajectory lost invariants")
    np.savez_compressed(args.output/"fields.npz",points=points,volumes=volumes,holes=data["holes"],
                        time=data["time"],**solution)
    record = dict(index=args.index, delta=args.delta,spacing=args.spacing,
        max_step=args.max_step,rtol=args.rtol,quadrature_order=args.order,scale=scale,
        specification=spec,nodes=len(points),mass_drift=drift,energy_increase=energy_increase,
        seconds=solution["seconds"],elapsed_seconds=time.perf_counter()-start,ordered_audit=args.audit_ordered)
    (args.output/"run.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print({k:record[k] for k in ("index","nodes","mass_drift","energy_increase","seconds")},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--index",type=int,required=True)
    for key in ("delta","spacing","max-step","rtol"):
        parser.add_argument("--"+key,type=float,required=True)
    parser.add_argument("--order",type=int,required=True)
    parser.add_argument("--audit-ordered",action="store_true")
    run(parser.parse_args())
