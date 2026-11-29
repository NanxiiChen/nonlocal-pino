"""Physics-informed learned time-step correction for the native reduced graph."""

import argparse
import json
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from docs.tasks.spinodal_direct_solve import read_json
from docs.tasks.spinodal_reduced_train import read_bank


def model_for(width,depth,seed):
    model = eqx.nn.MLP(11,1,width,depth,activation=jax.nn.gelu,key=jax.random.PRNGKey(seed))
    return eqx.tree_at(lambda layer:(layer.layers[-1].weight,layer.layers[-1].bias),model,
                       (jnp.zeros_like(model.layers[-1].weight),jnp.zeros_like(model.layers[-1].bias)))


def nonlinear(a, case, p):
    beta, mobility = p["beta"],p["mobility"]
    field = case["mean"]+case["U"]@a
    return -mobility*beta*case["eigenvalues"]*(case["U"].T@(case["volumes"]*field**3))


def operators(case, dt, p):
    exponent = dt*p["mobility"]*case["eigenvalues"]*(p["beta"]-p["epsilon"]**2*case["eigenvalues"])
    small = jnp.abs(exponent)<.03
    safe = jnp.where(small,1.,exponent)
    e = jnp.exp(exponent)
    first = jnp.where(small,1+exponent*(.5+exponent*(1/6+exponent/24)),jnp.expm1(exponent)/safe)
    second = jnp.where(small,.5+exponent*(1/6+exponent*(1/24+exponent/120)),
                       (jnp.expm1(exponent)/safe-1)/safe)
    return e,dt*first,dt*second


def step(model, coefficients, case, propagation, dt, p, learned):
    exp, h1, h2 = propagation
    f = nonlinear(coefficients,case,p)
    linear_stage = exp*coefficients
    forced = h1*f
    stage = linear_stage+forced
    correction = h2*(nonlinear(stage,case,p)-f)
    if learned:
        constant = jnp.ones_like(correction)
        features = jnp.stack((jnp.log1p(case["eigenvalues"])/8, constant*dt*4,
            jnp.tanh(coefficients**2*64), jnp.tanh(forced**2*64),
            jnp.tanh(correction**2*16384), jnp.tanh(coefficients*forced*64),
            jnp.tanh(coefficients*correction*1024), jnp.tanh(forced*correction*1024),
            constant*case["mean"], constant*jnp.linalg.norm(coefficients),
            constant*jnp.linalg.norm(forced)),axis=1)
        correction = correction * (1+.75*jnp.tanh(jax.vmap(model)(features)[:,0]))
    prediction = stage+correction
    return prediction,f,stage


def propagate(model, case, p, dt, steps, learned):
    propagation = operators(case,dt,p)

    def advance(a, _):
        prediction,_,_ = step(model,a,case,propagation,dt,p,learned)
        return prediction,prediction

    result = jax.lax.scan(advance,case["a0"],None,length=steps)[1]
    return jnp.concatenate((case["a0"][None],result),axis=0)


def train(args):
    start = time.perf_counter()
    bank = read_json(args.bank/"manifest.json")
    if bank["status"] != "passed" or bank["fem_fields_used"]:
        raise ValueError("Expected pure nonlocal native bank")
    args.output.mkdir(parents=True,exist_ok=False)
    rows = bank["records"]
    train_rows = [row for row in rows if row["role"]=="train"]
    validation_rows = [row for row in rows if row["role"]=="development"]
    if {r["index"] for r in train_rows}.intersection(r["index"] for r in validation_rows):
        raise ValueError("Leaking development geometry")
    inputs = ("U","volumes","eigenvalues","a0","mean","area","native_coefficients")
    train = {k:v for k,v in read_bank(args.bank,train_rows,True).items() if k in inputs}
    val = {k:v for k,v in read_bank(args.bank,validation_rows,True).items() if k in inputs}
    p = bank["specification"]["physical"]
    intervals = bank["parameters"]["snapshots"]-1
    if not 0 < args.stride <= intervals or intervals%args.stride:
        raise ValueError("Stride must divide the native trajectory intervals")
    steps = intervals//args.stride
    if not 1 <= args.unroll <= steps or args.physics_weight<=0:
        raise ValueError("Positive physics loss and safe unroll required")
    dt = p["terminal_time"]/steps
    model = model_for(args.width,args.depth,args.seed)
    if args.restart is not None:
        model = eqx.tree_deserialise_leaves(args.restart,model)
    lr = optax.cosine_decay_schedule(args.learning_rate,args.steps,alpha=.05)
    optim = optax.chain(optax.clip_by_global_norm(1.),optax.adamw(lr,weight_decay=1e-6))
    state = optim.init(eqx.filter(model,eqx.is_array))

    @eqx.filter_jit
    def update(model,state,cases,segments):
        def loss_per_case(model,case,segment):
            trajectory = case["native_coefficients"][::args.stride]
            target = jax.lax.dynamic_slice_in_dim(trajectory,segment+1,args.unroll)
            initial = trajectory[segment]
            propagation = operators(case,dt,p)
            _,_,h2 = propagation

            def advance(a,b):
                result,f,stage = step(model,a,case,propagation,dt,p,True)
                denominator = jnp.sum(b**2)+case["mean"]**2*case["area"]
                data_loss = jnp.sum((result-b)**2)/denominator
                # Exponential trapezoidal defect of the nonlinear forcing.
                defect = result-stage-h2*(nonlinear(result,case,p)-f)
                physics_loss = jnp.sum(defect**2)/denominator
                return result,(data_loss,physics_loss)

            _,(data_loss,physics_loss) = jax.lax.scan(advance,initial,target)
            return data_loss.mean(),physics_loss.mean()

        def objective(model):
            d,r = jax.vmap(lambda case,segment: loss_per_case(model,case,segment))(cases,segments)
            d,r = d.mean(),r.mean()
            return d+args.physics_weight*r,(d,r)

        (value,components),gradient = eqx.filter_value_and_grad(objective,has_aux=True)(model)
        updates,state = optim.update(gradient,state,eqx.filter(model,eqx.is_array))
        return eqx.apply_updates(model,updates),state,value,components

    @eqx.filter_jit
    def audit(model,data,learned):
        def assess(case):
            reference = case["native_coefficients"][::args.stride]
            calculated = propagate(model,case,p,dt,steps,learned)
            squared = jnp.sum(reference**2)+len(reference)*case["mean"]**2*case["area"]
            return jnp.sqrt(jnp.sum((calculated-reference)**2)/squared)
        return jax.vmap(assess)(data)

    baseline = np.asarray(audit(model,val,False))
    config = dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        model="Sign-equivariant learned correction of the modal nonlocal ETD2 stage",
        physics=p,dt=dt,steps_per_case=steps,native_bank=str(args.bank),fem_fields_used=False,
        native_development_indices=[r["index"] for r in validation_rows],
        native_training_indices=[r["index"] for r in train_rows],unlearned_native_errors=baseline.tolist())
    (args.output/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    print("unlearned native relative errors",baseline.tolist(),flush=True)
    best = float("inf")
    best_step = None
    rng = np.random.default_rng(args.seed+1)
    for i in range(1,args.steps+1):
        ids = jnp.asarray(rng.integers(len(train_rows),size=args.batch,dtype=np.int32))
        segments = jnp.asarray(rng.integers(steps-args.unroll+1,size=args.batch,dtype=np.int32))
        model,state,total,components = update(model,state,{k:v[ids] for k,v in train.items()},segments)
        if i==1 or i%args.evaluate_every==0 or i==args.steps:
            errors = np.asarray(audit(model,val,True))
            score = float(np.mean(errors))
            if not np.isfinite(score) or not np.isfinite(float(total)):
                raise ValueError(f"Nonfinite ETD PINO step {i}")
            record = dict(step=i,native_development=errors.tolist(),native_mean=score,
                native_training=float(components[0]),nonlocal_defect=float(components[1]),
                elapsed_seconds=time.perf_counter()-start,gpu_memory=jax.devices()[0].memory_stats())
            with (args.output/"native-validation.jsonl").open("a") as stream:
                stream.write(json.dumps(record,allow_nan=False)+"\n")
            print({k:v for k,v in record.items() if k!="gpu_memory"},flush=True)
            if score<best:
                best,best_step = score,i
                eqx.tree_serialise_leaves(args.output/"best-native.eqx",model)
    eqx.tree_serialise_leaves(args.output/"final.eqx",model)
    summary = dict(status="passed",steps=args.steps,best_step=best_step,best_native_mean=best,
                   elapsed_seconds=time.perf_counter()-start,gpu_memory=jax.devices()[0].memory_stats())
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(summary,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--restart",type=Path)
    for key in ("width","depth","seed","steps","batch","stride","unroll","evaluate-every"):
        parser.add_argument("--"+key,type=int,required=True)
    for key in ("learning-rate","physics-weight"):
        parser.add_argument("--"+key,type=float,required=True)
    train(parser.parse_args())
