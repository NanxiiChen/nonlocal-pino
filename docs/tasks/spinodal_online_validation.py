"""Independent native validation geometries and frozen-model scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from ml_collections import ConfigDict
import numpy as np
from scipy import sparse

from docs.tasks.spinodal_compact_online import compact_input
from docs.tasks.spinodal_direct_solve import read_fields, read_json, sha256
from examples.confined_ch2d.native_reference import native
from examples.confined_ch2d.operator_online import _cpu_worker


VALIDATION_DRAWS=tuple(range(1000000,1000032))


def build_one(job):
    config,draw,output=job
    start=time.perf_counter()
    data,record=compact_input(config,draw)
    n=record["nodes"]
    rows={key:value[:n] if key in ("points","volumes","initial","neighbors","coefficients") else value
          for key,value in data.items()}
    neighbors,coefficients=rows["neighbors"],rows["coefficients"]
    off=sparse.coo_matrix((coefficients.ravel(),(np.repeat(np.arange(n),coefficients.shape[1]),
                                               neighbors.ravel())),shape=(n,n)).tocsr()
    A=sparse.diags(coefficients.sum(axis=1))-off
    c=ConfigDict(config)
    c.geometry.holes=record["holes"]
    fields=native(c,rows["points"],rows["volumes"],A,.01,1e-9)
    mass_drift=float(np.max(np.abs(fields["mass"]-fields["mass"][0])))
    if mass_drift>1e-9 or np.max(np.diff(fields["energy"]))>1e-9:
        raise ValueError(f"Native validation lost graph invariants at draw {draw}")
    file=output/f"case-{draw}.npz"
    np.savez_compressed(file,**rows,holes=np.asarray(record["holes"]),
                        time=np.linspace(0,c.physical.terminal_time,c.reference.snapshots),**fields)
    return dict(index=draw,file=file.name,holes=record["holes"],nodes=n,degree=record["degree"],
                mass_drift=mass_drift,seconds=time.perf_counter()-start,sha256=sha256(file))


def prepare(root):
    output=root/"native-validation"
    output.mkdir(exist_ok=False)
    c=ConfigDict(read_json(root/"width-384.json"))
    c.operator.online=ConfigDict(read_json(root/"online-fine.json"))
    c.operator.compact_graph=ConfigDict(dict(kind="cartesian",spacing=.012,delta=.016,order=32))
    c.nl.delta=.016
    request=dict(role="native validation only",draws=VALIDATION_DRAWS,train_labels=False,
                 maximum_planned_training_draw=14080,physical=c.physical.to_dict(),
                 graph=c.operator.compact_graph.to_dict(),selection="Mean physical-volume phase error on 34 geometries",
                 existing_monitors=[1024,1031],fem_acceptance=list(range(1025,1031)))
    (output/"request.json").write_text(json.dumps(request,indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=4,initializer=_cpu_worker) as pool:
        rows=list(pool.map(build_one,((c.to_dict(),draw,output) for draw in VALIDATION_DRAWS)))
    (output/"manifest.json").write_text(json.dumps(dict(status="passed",**request,cases=rows),indent=2)+"\n")
    print(dict(status="passed",cases=len(rows),sum_seconds=sum(r["seconds"] for r in rows)),flush=True)


def score(root):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from examples.confined_ch2d.operator_training import build_network, fields
    from docs.tasks.spinodal_jvp_train import PAYLOAD

    reference=root/"native-validation"
    manifest=read_json(reference/"manifest.json")
    if manifest["status"]!="passed" or manifest["draws"]!=list(VALIDATION_DRAWS):
        raise ValueError("Require the frozen independent native validation cohort")
    base=root/"fine"
    meta=read_json(base/"config.json")
    c=ConfigDict(read_json(Path(meta["config_source"])))
    jax.config.update("jax_enable_x64",True)
    jax.config.update("jax_default_matmul_precision","highest")
    model=build_network(c,jax.random.split(jax.random.key(c.train.seed),3)[0])
    cases=[]
    for index in (1024,1031,*VALIDATION_DRAWS):
        if index in (1024,1031):
            inputs=read_fields(Path(meta["bank"])/f"case-{index}.npz",PAYLOAD)
            raw=read_fields(Path("reports/spinodal-spatial-only-bdf-20261123/compact-full")/str(index)/"fields.npz",
                            ("points","volumes","phi","time"))
        else:
            path=reference/f"case-{index}.npz"
            inputs=read_fields(path,PAYLOAD)
            raw=read_fields(path,("points","volumes","phi","time"))
        for key in ("points","volumes"):
            np.testing.assert_array_equal(inputs[key],raw[key])
        n,k=inputs["neighbors"].shape
        nmax,kmax=c.operator.online.max_points,c.operator.online.max_neighbors
        neighbors=np.broadcast_to(np.arange(nmax,dtype=np.int32)[:,None],(nmax,kmax)).copy()
        neighbors[:n,:k]=inputs["neighbors"]
        padded=dict(points=np.pad(inputs["points"],((0,nmax-n),(0,0))),
                    volumes=np.pad(inputs["volumes"],(0,nmax-n)),initial=np.pad(inputs["initial"],(0,nmax-n)),
                    neighbors=neighbors,coefficients=np.pad(inputs["coefficients"],((0,nmax-n),(0,kmax-k))),
                    condition=inputs["condition"],condition_weights=inputs["condition_weights"])
        data={key:jnp.asarray(value,dtype=jnp.int32 if key=="neighbors" else jnp.float32)
              for key,value in padded.items()}
        cases.append((index,data,raw))

    @eqx.filter_jit
    def predict(net,data,times):
        return fields(net,data,times,c)[...,0]

    candidates=[(root/"coarse/model-final.eqx",20000)]
    monitor_history={}
    for label in ("fine","fine-extension"):
        folder=root/label
        if not (folder/"summary.json").is_file():
            continue
        summary=read_json(folder/"summary.json")
        monitor_history.update({row["step"]:row["native"] for row in
                                map(json.loads,(folder/"history.jsonl").read_text().splitlines())})
        candidates.extend((path,int(path.stem.removeprefix("model-")))
                          for path in sorted(folder.glob("model-[0-9]*.eqx")))
        candidates.extend(((folder/"best-native.eqx",summary["best_step"]),
                           (folder/"model-final.eqx",summary["end_step"])))
    seen=set()
    results=[]
    for path,step in sorted(candidates,key=lambda row:row[1]):
        digest=sha256(path)
        if digest in seen:
            continue
        seen.add(digest)
        net=eqx.tree_deserialise_leaves(path,model)
        errors={}
        for index,data,raw in cases:
            n=len(raw["points"])
            reached=np.asarray(predict(net,data,jnp.asarray(raw["time"],dtype=jnp.float32)),dtype=float)[:,:n]
            error=np.sqrt(np.sum((reached-raw["phi"])**2*raw["volumes"])/np.sum(raw["phi"]**2*raw["volumes"]))
            errors[str(index)]=float(error)
        row=dict(checkpoint=str(path),sha256=digest,step=step,native=errors,
                 native_mean=float(np.mean(list(errors.values()))),native_worst=max(errors.values()))
        for index in (1024,1031):
            np.testing.assert_allclose(errors[str(index)],monitor_history[step][str(index)],rtol=0,atol=5e-6)
        results.append(row)
        print(step,row["native_mean"],row["native_worst"],flush=True)
    selected=min(results,key=lambda row:row["native_mean"])
    result=dict(status="passed",validation_indices=[case[0] for case in cases],
                role="independent native-only checkpoint selection",results=results,selected=selected,
                reference=str(reference/"manifest.json"))
    with (root/"native-validation-checkpoints.json").open("x") as stream:
        json.dump(result,stream,indent=2);stream.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","score"))
    parser.add_argument("--study",type=Path,required=True)
    options=parser.parse_args()
    if options.action=="prepare":
        prepare(options.study)
    else:
        score(options.study)
