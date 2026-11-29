"""Prepare a pure nonlocal modal training bank from geometry-only inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

from ml_collections import ConfigDict
import numpy as np

from docs.tasks.spinodal_cartesian_nonlocal import cartesian_quadrature, lattice_scale
from docs.tasks.spinodal_direct_solve import graph, read_fields, read_json
from docs.tasks.spinodal_reduced_nonlocal import basis, integrate, spectral_decomposition
from examples.confined_ch2d.problem import initial_field


def condition(holes, geometry):
    center, axes = np.asarray(geometry["center"]), np.asarray(geometry["axes"])
    normalized = np.column_stack(((holes[:,:2]-center)/axes, holes[:,2]/min(axes)))
    # Standardize by nondimensional geometry scales, retaining the ordered holes.
    return normalized.ravel()


def physical_dictionary(points, geometry, width):
    """Tensor-product physical cosines on the bounding box of the ellipse."""
    center, axes = np.asarray(geometry["center"]), np.asarray(geometry["axes"])
    xy = (points-center+axes)/(2*axes)
    x,y = np.moveaxis(np.cos(np.pi*xy[...,None]*np.arange(width)),1,0)
    return (x[:,:,None]*y[:,None,:]).reshape(len(points),width**2)


def stable_rate(eigenvalues, physics):
    return np.maximum(physics["mobility"]*eigenvalues*
                      (physics["epsilon"]**2*eigenvalues-physics["beta"]),0)


def build_case(args):
    start = time.perf_counter()
    spec, index, holes, parameters, path, role = args
    delta, spacing = parameters["delta"], parameters["spacing"]
    quadrature_order = parameters["quadrature_order"]
    mode_count, width = parameters["mode_count"], parameters["dictionary_width"]
    points, volumes = cartesian_quadrature(spec["geometry"],holes,spacing,quadrature_order)
    A, pairs, visible = graph(points,volumes,holes,delta,True)
    S, modes = spectral_decomposition(A*lattice_scale(delta,spacing),volumes,mode_count)
    phi0 = initial_field(points,ConfigDict(spec),xp=np)
    U, lam, mean, a0 = basis(volumes,S,modes,phi0)
    if len(lam) != mode_count+1:
        raise ValueError("Need a nonzero initial complement for matching mode capacities")
    projection = (U.T*volumes) @ physical_dictionary(points,spec["geometry"],width)
    rate = stable_rate(lam,spec["physical"])
    times = np.linspace(0,spec["physical"]["terminal_time"],parameters["snapshots"])
    t0 = time.perf_counter()
    sol = integrate(U,lam,mean,a0,volumes,times,spec["physical"],parameters["max_step"],parameters["rtol"])
    lift = np.exp(-times[:,None]*rate[None])*a0
    complement = np.linalg.lstsq(projection, (sol["coefficients"]-lift).T,rcond=1e-7)
    residual = (sol["coefficients"]-lift).T-projection@complement[0]
    oracle = np.linalg.norm(residual)/np.linalg.norm(sol["phi"]*np.sqrt(volumes))
    mass_drift = float(np.max(abs(sol["mass"]-sol["mass"][0])))
    if oracle > .005 or mass_drift > 1e-10 or np.max(np.diff(sol["energy"])) > 1e-9:
        raise ValueError(f"Case {index} fails oracle/manifold validation: {oracle}, {mass_drift}")
    np.savez(path, U=U.astype(np.float32), volumes=volumes.astype(np.float32), points=points,
        holes=holes, time=times, eigenvalues=lam.astype(np.float32), a0=a0.astype(np.float32),
        lift_rate=rate.astype(np.float32), mean=np.float32(mean),
        projection=projection.astype(np.float32), native_coefficients=sol["coefficients"].astype(np.float32),
        conditions=condition(holes,spec["geometry"]).astype(np.float32))
    return dict(index=index, role=role, file=path.name, nodes=len(points), edges=int(np.sum(visible)),
                oracle_area_relative=float(oracle), projected_mass_drift=mass_drift,
                integration_seconds=time.perf_counter()-t0, elapsed_seconds=time.perf_counter()-start)



def validate_cached(job):
    spec, index, holes, params, path, role = job
    data = read_fields(path,("points","volumes","holes","time","U","mean","projection",
                             "a0","lift_rate","native_coefficients","eigenvalues"))
    np.testing.assert_array_equal(data["holes"],holes)
    np.testing.assert_array_equal(data["time"],
        np.linspace(0,spec["physical"]["terminal_time"],params["snapshots"]))
    volume, U = data["volumes"].astype(float), data["U"].astype(float)
    lam = data["eigenvalues"].astype(float)
    a0 = data["a0"].astype(float)
    mean = float(data["mean"])
    projection = data["projection"].astype(float)
    native = data["native_coefficients"].astype(float)
    np.testing.assert_allclose(stable_rate(lam,spec["physical"]),data["lift_rate"],rtol=2e-7,atol=1e-5)
    if U.shape != (len(volume),params["mode_count"]+1) or projection.shape != (
            len(lam),params["dictionary_width"]**2) or not np.all(volume>0):
        raise ValueError(f"Cached bank case {index} has mismatched dimensions")
    np.testing.assert_allclose(mean+U@a0,initial_field(data["points"],ConfigDict(spec),xp=np),
                               atol=4e-7,rtol=0)
    phi = mean+native@U.T
    mass_drift = float(np.max(np.abs((phi-phi[0])@volume)))
    energy = .25*spec["physical"]["beta"]*((phi**2-1)**2@volume) + (
             .5*spec["physical"]["epsilon"]**2*(native**2@lam))
    lift = np.exp(-data["time"][:,None]*data["lift_rate"])*a0
    target = (native-lift).T
    coefficient = np.linalg.lstsq(projection,target,rcond=1e-7)[0]
    oracle = np.linalg.norm(target-projection@coefficient)/np.linalg.norm(phi*np.sqrt(volume))
    if oracle>.005 or mass_drift>2e-8 or np.max(np.diff(energy))>2e-8:
        raise ValueError(f"Cached case {index} fails independent FP32 validation")
    return dict(index=index,role=role,file=path.name,nodes=len(volume),
                oracle_area_relative=float(oracle),projected_mass_drift=mass_drift,
                elapsed_seconds=None, reused_after_audit=True)


def run(args):
    source = read_json(args.native/"manifest.json")
    if source["status"] != "passed" or not set(args.development).issubset(source["test_indices"]):
        raise ValueError("Expected a qualified geometry bank and explicit held-out indices")
    if not 4 <= args.training_count <= len(source["train_indices"]) or args.workers < 1:
        raise ValueError("Explicit valid bank size and worker count required")
    validation = set(args.development)
    if len(validation) != len(args.development) or not validation:
        raise ValueError("Development indices must be unique and nonempty")
    rng = np.random.default_rng(args.seed)
    selected = list(rng.permutation(source["train_indices"])[:args.training_count])
    if validation.intersection(selected):
        raise ValueError("Development geometries cannot enter training")
    if args.resume:
        if not args.output.is_dir() or (args.output/"manifest.json").exists():
            raise ValueError("Resume requires the exact incomplete, stopped bank")
    else:
        args.output.mkdir(parents=True,exist_ok=False)
    params = dict(delta=args.delta,spacing=args.spacing,mode_count=args.modes,
        dictionary_width=args.dictionary_width,snapshots=args.snapshots,
        max_step=args.max_step,rtol=args.rtol,quadrature_order=args.quadrature_order)
    jobs = []
    for index, role in [(int(i),"train") for i in selected] + [(i,"development") for i in args.development]:
        rec = source["conditions"][index]
        if rec["index"] != index:
            raise ValueError("Geometry ordering does not match the published cohort identity")
        jobs.append((source["specification"],index,np.asarray(rec["holes"]),params,
                     args.output/f"case_{index}.npz",role))
    records = {}
    begin = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(validate_cached if args.resume and job[4].exists() else build_case,job):job[1]
                 for job in jobs}
        for count,future in enumerate(as_completed(futures),1):
            idx = futures[future]
            try:
                records[idx] = future.result()
            except Exception as error:
                raise RuntimeError(f"Failed pure nonlocal bank case {idx}") from error
            if count==1 or count%8==0 or count==len(jobs):
                print(json.dumps(dict(completed=count,total=len(jobs),id=idx,
                      seconds=time.perf_counter()-begin)),flush=True)
    manifest = dict(status="passed",geometry_source=str(args.native),specification=source["specification"],
        source_training_cases=[int(i) for i in selected],development=args.development,
        records=[records[job[1]] for job in jobs],seed=args.seed,parameters=params,
        elapsed_seconds=time.perf_counter()-begin,fem_fields_used=False)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("native","output"):
        parser.add_argument("--"+option,type=Path,required=True)
    for option in ("delta","spacing","max-step","rtol"):
        parser.add_argument("--"+option,type=float,required=True)
    for option in ("training-count","workers","modes","dictionary-width","snapshots","quadrature-order","seed"):
        parser.add_argument("--"+option,type=int,required=True)
    parser.add_argument("--development",type=int,nargs="+",required=True)
    parser.add_argument("--resume",action="store_true")
    run(parser.parse_args())
