"""Matched pure-residual Spinodal PINO with the original continuous phase and JVP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np
from scipy import sparse

from docs.tasks.spinodal_direct_solve import read_fields, read_json, sha256
from docs.tasks.spinodal_sparse_metric import SparseStableMetric
from examples.confined_ch2d.operator_comparison import configure_comparison
from examples.confined_ch2d.operator_precision import make_compute_optimizer
from examples.confined_ch2d.operator_training import (
    apply_operator, build_network, fields, make_loss, operator_temporal_samples, phase, prepare,
)


PAYLOAD = ("points","volumes","neighbors","coefficients","initial","condition","condition_weights")
DEVELOPMENT = (1024,1031)


def payloads(root,manifest,limits=None):
    """CPU raw physical inputs and one fixed-shape device bank."""
    keys = (*manifest["train"],*manifest["eval"])
    paths = {row["index"]: root/row["file"] for row in manifest["records"]}
    data = [read_fields(paths[index],PAYLOAD) for index in keys]
    nmax = max(len(case["points"]) for case in data)
    kmax = max(case["neighbors"].shape[1] for case in data)
    if limits is not None:
        if nmax > limits.max_points or kmax > limits.max_neighbors:
            raise ValueError("Initial compact bank exceeds explicit rolling padding capacity")
        nmax,kmax=limits.max_points,limits.max_neighbors
    packed = {name:[] for name in PAYLOAD}
    for case in data:
        n,k = case["neighbors"].shape
        for name in ("volumes","initial"):
            packed[name].append(np.pad(case[name],(0,nmax-n)).astype(np.float32))
        packed["points"].append(np.pad(case["points"],((0,nmax-n),(0,0))).astype(np.float32))
        neighbors=np.broadcast_to(np.arange(nmax,dtype=np.int32)[:,None],(nmax,kmax)).copy()
        neighbors[:n,:k]=case["neighbors"]
        packed["neighbors"].append(neighbors)
        packed["coefficients"].append(np.pad(case["coefficients"],
                                     ((0,nmax-n),(0,kmax-k))).astype(np.float32))
        for name in ("condition","condition_weights"):
            packed[name].append(case[name].astype(np.float32))
    device = jax.device_put({name:np.stack(values) for name,values in packed.items()})
    position = {index:slot for slot,index in enumerate(keys)}
    return data,device,position


class MetricPool:
    """Pure action of the original stable resolvent, with per-ID LU reuse."""

    def __init__(self,cases,physics,workers):
        self.cases=cases
        self.physics=physics
        self.factors={}
        self.workers=ThreadPoolExecutor(max_workers=workers)

    def close(self):
        self.workers.shutdown()

    def install(self,slots,updates):
        """Install physical rows and invalidate every overwritten slot factor."""
        for offset,slot in enumerate(slots):
            volumes=updates["volumes"][offset]
            n=np.count_nonzero(volumes)
            if not n or np.any(volumes[:n]<=0) or np.any(volumes[n:]!=0):
                raise ValueError("Rolling inputs require positive physical nodes before padding")
            case={key:updates[key][offset,:n].copy() for key in ("points","volumes","initial","neighbors","coefficients")}
            if np.any(case["neighbors"]>=n):
                raise ValueError("Rolling physical graph points outside its node range")
            self.cases[int(slot)]=case
            self.factors.pop(int(slot),None)

    def metric(self,slot):
        if slot not in self.factors:
            d=self.cases[slot]
            n=len(d["volumes"])
            nb,off=d["neighbors"],d["coefficients"]
            A=sparse.diags(off.sum(axis=1))+sparse.coo_matrix(
                (-off.ravel(),(np.repeat(np.arange(n),nb.shape[1]),nb.ravel())),
                shape=(n,n)).tocsr()
            self.factors[slot]=SparseStableMetric(A,d["volumes"],d["initial"],self.physics)
        return self.factors[slot]

    def apply(self, rhs, slots, transpose):
        rhs,slots=np.asarray(rhs),np.asarray(slots)
        output=np.zeros_like(rhs)

        def group(slot):
            indices=np.flatnonzero(slots==slot)
            metric=self.metric(int(slot))
            n=len(metric.root)
            packed=rhs[indices,:,:n].reshape(-1,n).T
            result=metric.apply(packed.astype(np.float64),transpose)
            output[indices,:,:n]=result.T.reshape(len(indices),rhs.shape[1],n)

        list(self.workers.map(group,np.unique(slots)))
        return output

    def implementation(self):
        def invoke(rhs,slots,transpose):
            func = self.backward if transpose else self.forward
            return jax.pure_callback(func,jax.ShapeDtypeStruct(rhs.shape,rhs.dtype),rhs,slots)

        @jax.custom_vjp
        def precondition(rhs,slots):
            return invoke(rhs,slots,False)

        def apply_fwd(rhs,slots):
            return invoke(rhs,slots,False),slots

        def apply_bwd(slots,cotangent):
            return invoke(cotangent,slots,True),None

        precondition.defvjp(apply_fwd,apply_bwd)
        return precondition

    def forward(self,rhs,slots):
        return self.apply(rhs,slots,False)

    def backward(self,rhs,slots):
        return self.apply(rhs,slots,True)


def loss_for(c,metric):
    p=c.physical

    def one(model,data,times):
        prepared=prepare(model,data)

        def at(t):
            v,dv=jax.jvp(lambda tau:phase(model,prepared,tau,data,c),(t,),(jnp.ones_like(t),))
            chemical=p.beta*(v**3-v)+p.epsilon**2*apply_operator(v,data)
            return p.terminal_time*(dv+p.mobility*apply_operator(chemical,data))

        return jax.vmap(jax.checkpoint(at))(times)

    def loss(model,batch,slots,times):
        # Preserve the comparison preset's positive-time PDE measure.
        residual=jax.vmap(one,in_axes=(None,0,None))(model,batch,times[1:])
        weighted=metric(residual,slots)
        v=batch["volumes"]
        return jnp.mean(jnp.sum(weighted**2*v[:,None,:],axis=-1)/v.sum(axis=-1)[:,None])

    return loss


def norm_tree(tree):
    return np.sqrt(sum(np.linalg.norm(np.asarray(leaf).astype(float))**2
                       for leaf in jax.tree.leaves(tree) if eqx.is_inexact_array(leaf)))


def verify_gradient(model,bank,position,raw,metric_pool,sparse_loss,c):
    from examples.confined_ch2d.operator_metrics import linear_stable_resolvent

    slot=position[1024]
    case=raw[slot]
    v=case["volumes"]
    p=c.physical
    original,_=linear_stable_resolvent(v,case["neighbors"],case["coefficients"],case["initial"],
                                       p.beta,p.epsilon,p.mobility,p.terminal_time)
    n=bank["points"].shape[1]
    npad=n-len(v)
    dense=np.pad(original,((0,npad),(0,npad)))[None].astype(np.float32)
    batch=jax.tree.map(lambda x:x[slot:slot+1],bank)
    times=jnp.asarray([0.,.375,1.5],dtype=jnp.float32)
    old=eqx.filter_jit(eqx.filter_value_and_grad(make_loss(c)))
    new=eqx.filter_jit(eqx.filter_value_and_grad(sparse_loss))
    av,ag=old(model,dict(batch,metric=jnp.asarray(dense)),times)
    bv,bg=new(model,batch,jnp.asarray([slot],dtype=jnp.int32),times)
    gradient=norm_tree(jax.tree.map(lambda a,b:a-b,ag,bg))/norm_tree(ag)
    value=abs(float(av-bv))/abs(float(av))
    if max(gradient,value)>8e-5:
        raise ValueError(f"Exact residual reproduction failed: {value=}, {gradient=}")
    return dict(value_relative=value,gradient_relative=float(gradient),
                growing_modes=metric_pool.metric(slot).growing.shape[-1],
                time=times.tolist(),metric="Dense value/grad witness at fixed model and geometry")


def run(args):
    if not 0<args.microbatch<=16 or 16%args.microbatch:
        raise ValueError("Microbatch must exactly divide the original 16-case optimizer batch")
    if min(args.steps,args.solver_workers,args.evaluate_every,args.save_every) <= 0 or args.start_step < 0:
        raise ValueError("Update counts, workers and checkpoint intervals must be positive")
    if args.cold_start:
        if args.start_step != 0 or args.model is not None or args.optimizer is not None:
            raise ValueError("Cold start requires step zero and fresh model and optimizer state")
    elif args.model is None or args.optimizer is None:
        raise ValueError("Checkpoint continuation requires both model and optimizer")
    jax.config.update("jax_enable_x64",True)
    jax.config.update("jax_default_matmul_precision","highest")
    clock=time.perf_counter()
    manifest=read_json(args.bank/"manifest.json")
    config_source=Path(args.config) if args.config is not None else Path(manifest["config_source"])
    c=ConfigDict(read_json(config_source))
    configure_comparison(c)
    online=args.online_settings is not None
    if online:
        if manifest["graph"]["kind"]!="cartesian":
            raise ValueError("Compact rolling training requires an explicit Cartesian graph")
        c.operator.online=ConfigDict(read_json(args.online_settings))
        c.operator.compact_graph=ConfigDict(manifest["graph"])
        c.nl.delta=manifest["graph"]["delta"]
        c.train.iterations=args.start_step+args.steps
        if args.start_step>0:
            c.train.continuation=dict(checkpoint=str(args.model))
        if args.start_step>c.operator.online.origin_step and args.online_state is None:
            raise ValueError("Rolling continuation requires the matching saved geometry pool state")
    elif args.online_state is not None:
        raise ValueError("Rolling state requires explicit online settings")
    if (manifest["status"]!="passed" or manifest["evolved_fields_read"]
            or c.loss.initial_residual_fraction!=0 or c.operator.condition_batch!=16
            or c.sample.Nt!=16 or c.operator.spatial_discretization!="nonlocal"):
        raise ValueError("Expected untouched positive-time nonlocal JVP configuration and pure inputs")
    if manifest["train"]!=list(range(1024)) or set(DEVELOPMENT).intersection(manifest["train"]):
        raise ValueError("Original 1024 inputs and disjoint development cases required")
    args.output.mkdir(parents=True,exist_ok=False)
    data,bank,position=payloads(args.bank,manifest,c.operator.online if online else None)
    keys=jax.random.split(jax.random.key(c.train.seed),3)
    model=build_network(c,keys[0])
    optimizer=make_compute_optimizer(c)
    state=optimizer.init(eqx.filter(model,eqx.is_array))
    if args.cold_start:
        initial_model=args.output/"model-0.eqx"
        initial_optimizer=args.output/"optimizer-0.eqx"
        eqx.tree_serialise_leaves(initial_model,model)
        eqx.tree_serialise_leaves(initial_optimizer,state)
        initialization=dict(mode="fresh",seed=c.train.seed,model=str(initial_model),
                            optimizer=str(initial_optimizer),model_sha256=sha256(initial_model),
                            optimizer_sha256=sha256(initial_optimizer))
        checkpoint_sources=dict(source_model=None,source_optimizer=None,
                                source_model_hash=None,source_optimizer_hash=None)
        geometry_pool="fixed original 1024 geometries"
    else:
        model=eqx.tree_deserialise_leaves(args.model,model)
        state=eqx.tree_deserialise_leaves(args.optimizer,state)
        initialization=dict(mode="checkpoint",seed=c.train.seed)
        checkpoint_sources=dict(source_model=str(args.model),source_optimizer=str(args.optimizer),
                                source_model_hash=sha256(args.model),source_optimizer_hash=sha256(args.optimizer))
        geometry_pool="same fixed original 1024 throughout both continuation arms"
    if online:
        geometry_pool="asynchronous rolling geometry pool"
        config_source=args.output/"physics-config.json"
        config_source.write_text(c.to_json(indent=2)+"\n")
    p=manifest["specification"]["physical"]
    pool=MetricPool(data,p,args.solver_workers)
    loss=loss_for(c,pool.implementation())
    history=args.output/"history.jsonl"
    record=dict(bank=str(args.bank),graph=manifest["graph"],**checkpoint_sources,
                initialization=initialization,physical=c.physical.to_dict(),
                config_source=str(config_source),start_step=args.start_step,steps=args.steps,
                microbatch=args.microbatch,original_batch=16,original_times=16,training_labels=False,
                fem_fields_read=False,derivative="continuous-time JAX JVP",
                count=len(manifest["train"]),max_nodes=bank["points"].shape[1],
                geometry_pool=geometry_pool,
                delta=manifest["graph"]["delta"],loss_metric="exact stable resolvent, sparse solve and adjoint")
    if online:
        record["online"]=c.operator.online.to_dict()
        record["execution"]=dict(device=jax.devices()[0].device_kind,xla_flags=os.environ["XLA_FLAGS"],
                                 jax=jax.__version__,equinox=eqx.__version__)
    (args.output/"config.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    if args.gradient_audit:
        print("Starting dense/sparse JVP gradient witness",flush=True)
        audit=verify_gradient(model,bank,position,data,pool,loss,c)
        (args.output/"gradient-audit.json").write_text(json.dumps(audit,indent=2)+"\n")
        print("GRADIENT",json.dumps(audit),flush=True)

    @eqx.filter_jit
    def update(net,state,device_bank,slots,times):
        groups=slots.reshape(-1,args.microbatch)
        zeros=jax.tree.map(jnp.zeros_like,eqx.filter(net,eqx.is_inexact_array))

        def per_group(carry,ids):
            batch=jax.tree.map(lambda a:a[ids],device_bank)
            value,gradient=eqx.filter_value_and_grad(loss)(net,batch,ids,times)
            return jax.tree.map(lambda a,b:a+b,carry,gradient),value

        gradients,losses=jax.lax.scan(per_group,zeros,groups)
        gradients=jax.tree.map(lambda a:a/len(groups),gradients)
        changes,next_state=optimizer.update(gradients,state,net)
        return eqx.apply_updates(net,changes),next_state,losses.mean()

    @eqx.filter_jit
    def predict(model,case,times):
        return fields(model,case,times,c)[...,0]

    reference={}
    for index in DEVELOPMENT:
        d=read_fields(args.native_reference/str(index)/"fields.npz",("phi","time","points","volumes"))
        slot=position[index]
        for key in ("points","volumes"):
            np.testing.assert_array_equal(d[key],data[slot][key])
        reference[index]=(slot,d)

    def assess(net,step):
        errors={}
        for index,(slot,ref) in reference.items():
            case=jax.tree.map(lambda a:a[slot],bank)
            reached=np.asarray(predict(net,case,jnp.asarray(ref["time"],dtype=jnp.float32)))[:,:len(ref["volumes"])]
            weights=ref["volumes"]
            norm=float(np.sum(ref["phi"]**2*weights))
            errors[index]=float(np.sqrt(np.sum((reached-ref["phi"])**2*weights)/norm))
        values=dict(step=step,native=errors,native_mean=float(np.mean(list(errors.values()))),
                    seconds=time.perf_counter()-clock)
        with history.open("a") as f:f.write(json.dumps(values,allow_nan=False)+"\n")
        print("AUDIT",json.dumps(values),flush=True)
        return values["native_mean"]

    rolling=None
    if online:
        from examples.confined_ch2d.operator_online import RollingGeometryPool
        from docs.tasks.spinodal_compact_online import compact_input
        forbidden=[read_fields(args.bank/f"case-{index}.npz",("holes",))["holes"] for index in manifest["eval"]]
        provenance=None if args.online_state is None else dict(online_state=str(args.online_state))
        rolling=RollingGeometryPool(c,args.output,args.start_step,provenance,forbidden,
                                   on_replace=pool.install,input_builder=compact_input)
        bank=rolling.start(bank)
    timings=[]
    draw_ids,draw_times=[],[]
    actual_geometry=[]
    best=assess(model,args.start_step)
    best_step=args.start_step
    eqx.tree_serialise_leaves(args.output/"best-native.eqx",model)
    if rolling is not None:
        eqx.tree_serialise_leaves(args.output/"optimizer-best-native.eqx",state)
        (args.output/"best-native-inputs.json").write_text(rolling.save_state(args.start_step).read_text())
    print("Starting matched pure-physics updates",flush=True)
    try:
        for i in range(1,args.steps+1):
            s=args.start_step+i
            if rolling is not None:
                bank=rolling.refresh(bank,s)
            ids=jax.random.randint(jax.random.fold_in(keys[1],s),(16,),0,len(manifest["train"]))
            times,_=operator_temporal_samples(c,s,jax.random.fold_in(keys[2],s))
            start=time.perf_counter()
            model,state,value=update(model,state,bank,ids,times)
            value=float(value)
            timings.append(time.perf_counter()-start)
            draw_ids.append(np.asarray(ids))
            draw_times.append(np.asarray(times))
            if rolling is not None:
                actual_geometry.append(rolling.draw_ids[np.asarray(ids)].copy())
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite physics loss at step {s}")
            if i in (1,4,16,32) or i%100==0:
                print("UPDATE",json.dumps(dict(step=s,loss=value,
                    mean_recent=float(np.mean(timings[-20:])),factors=len(pool.factors),
                    memory=jax.devices()[0].memory_stats())),flush=True)
            if i%args.evaluate_every==0 or i==args.steps:
                score=assess(model,s)
                if score<best:
                    best,best_step=score,s
                    eqx.tree_serialise_leaves(args.output/"best-native.eqx",model)
                    if rolling is not None:
                        eqx.tree_serialise_leaves(args.output/"optimizer-best-native.eqx",state)
                        (args.output/"best-native-inputs.json").write_text(rolling.save_state(s).read_text())
            if i%args.save_every==0:
                eqx.tree_serialise_leaves(args.output/f"model-{s}.eqx",model)
                eqx.tree_serialise_leaves(args.output/f"optimizer-{s}.eqx",state)
                if rolling is not None:
                    path=args.output/f"online_pool_{s:06d}.json"
                    if not path.exists():
                        rolling.save_state(s)
    finally:
        if rolling is not None:
            rolling.close()
        pool.close()
    eqx.tree_serialise_leaves(args.output/"model-final.eqx",model)
    eqx.tree_serialise_leaves(args.output/"optimizer-final.eqx",state)
    tape=dict(geometry_ids=np.asarray(draw_ids),physical_times=np.asarray(draw_times),
              warm_seconds=np.asarray(timings))
    if rolling is not None:
        tape["geometry_draw_ids"]=np.asarray(actual_geometry)
        path=args.output/f"online_pool_{s:06d}.json"
        if not path.exists():
            rolling.save_state(s)
    np.savez(args.output/"paired_dynamics.npz",**tape)
    result=dict(status="passed",end_step=s,best_step=best_step,native_mean=best,
                wall_seconds=time.perf_counter()-clock,first_step_seconds=timings[0],
                warm_median_seconds=float(np.median(timings[min(8,len(timings)-1):])),
                max_gpu_memory=jax.devices()[0].memory_stats(),training_labels=False)
    if rolling is not None:
        result["online"]=rolling.summary()
        result["device"]=jax.devices()[0].device_kind
    (args.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("bank","native-reference","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--optimizer",type=Path)
    parser.add_argument("--cold-start",action="store_true")
    for key in ("start-step","steps","microbatch","solver-workers","evaluate-every","save-every"):
        parser.add_argument("--"+key,type=int,required=True)
    parser.add_argument("--gradient-audit",action="store_true")
    parser.add_argument("--config",type=Path)
    parser.add_argument("--online-settings",type=Path)
    parser.add_argument("--online-state",type=Path)
    run(parser.parse_args())
