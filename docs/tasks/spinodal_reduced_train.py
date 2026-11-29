"""Train a nonlocal PINO with projected physics and native trajectory pretraining."""

import argparse
import json
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from docs.tasks.spinodal_direct_solve import read_fields, read_json


BANK_FIELDS = ("conditions","projection","a0","lift_rate","eigenvalues","mean","native_coefficients")


def model_for(dictionary_count, args):
    model = eqx.nn.MLP(8+2*args.time_frequencies,dictionary_count,args.width,args.depth,
                       activation=jax.nn.gelu,key=jax.random.PRNGKey(args.seed))
    return eqx.tree_at(lambda net: (net.layers[-1].weight,net.layers[-1].bias), model,
                       (model.layers[-1].weight*.02,model.layers[-1].bias*.02))


def predict(model, case, clocks, frequency, terminal, offset, scale):
    conditions = (case["conditions"]-offset)/scale

    def forward(t):
        fraction = t/terminal
        angle = jnp.pi*fraction*frequency
        time_features = jnp.concatenate((jnp.array([fraction,jnp.log1p(20*fraction)/jnp.log(21)]),
                                         jnp.sin(angle),jnp.cos(angle)))
        coefficients = model(jnp.concatenate((conditions,time_features)))
        return jnp.exp(-t*case["lift_rate"])*case["a0"]+fraction*(case["projection"]@coefficients)

    return jax.vmap(forward)(clocks)


def loss_data(prediction, target, case):
    denominator = jnp.sum(target**2,axis=-1) + case["mean"]**2 * case["area"]
    return jnp.mean(jnp.sum((prediction-target)**2,axis=-1)/denominator)


def loss_physics(prediction, derivative, target, case, physical):
    U, volume = case["U"], case["volumes"]
    phi = case["mean"] + U@prediction.T
    beta, epsilon, mobility, terminal = physical
    chemical = beta * (U.T @ (volume[:,None]*(phi**3-phi))).T
    chemical += epsilon**2*case["eigenvalues"]*prediction
    residual = derivative + mobility*case["eigenvalues"]*chemical
    weight = terminal/(1+terminal*case["lift_rate"])
    denominator = jnp.sum(target**2,axis=-1) + case["mean"]**2 * case["area"]
    return jnp.mean(jnp.sum((residual*weight)**2,axis=-1)/denominator)


def read_bank(root, records, load_basis):
    cases = [read_fields(root / row["file"],("volumes",*BANK_FIELDS,
                       *(("U",) if load_basis else ()))) for row in records]
    bank = {key: np.stack([case[key] for case in cases]) for key in BANK_FIELDS}
    bank["area"] = np.array([case["volumes"].sum() for case in cases],dtype=np.float32)
    if load_basis:
        nmax = max(len(case["volumes"]) for case in cases)
        eig = len(bank["a0"][0])
        bank["U"] = np.zeros((len(cases),nmax,eig),dtype=np.float32)
        bank["volumes"] = np.zeros((len(cases),nmax),dtype=np.float32)
        for i,case in enumerate(cases):
            n = len(case["volumes"])
            bank["U"][i,:n] = case["U"]
            bank["volumes"][i,:n] = case["volumes"]
    return jax.device_put(bank)


def run(args):
    start = time.perf_counter()
    bank = read_json(args.bank/"manifest.json")
    if bank["status"] != "passed" or bank["fem_fields_used"] is not False:
        raise ValueError("Training requires a qualified pure nonlocal bank")
    if args.pretrain < 0 or args.physics_steps <= 0 or args.physics_weight <= 0:
        raise ValueError("Expected an explicit positive nonlocal PDE training stage")
    args.output.mkdir(parents=True,exist_ok=False)
    native_train = [record for record in bank["records"] if record["role"]=="train"]
    native_val = [record for record in bank["records"] if record["role"]=="development"]
    if set(r["index"] for r in native_train).intersection(r["index"] for r in native_val):
        raise ValueError("Development geometries cannot enter the objective")
    train = read_bank(args.bank,native_train,True)
    val = read_bank(args.bank,native_val,False)
    physical = bank["specification"]["physical"]
    terminal = physical["terminal_time"]
    physical = (physical["beta"],physical["epsilon"],physical["mobility"],terminal)
    times = jnp.linspace(0,terminal,bank["parameters"]["snapshots"])
    frequency = jnp.arange(1,args.time_frequencies+1,dtype=jnp.float32)
    offset = train["conditions"].mean(axis=0)
    scale = train["conditions"].std(axis=0)
    if float(scale.min()) <= 0:
        raise ValueError("Degenerate geometry condition")
    dictionary_count = train["projection"].shape[-1]
    model = model_for(dictionary_count,args)
    if args.restart is not None:
        model = eqx.tree_deserialise_leaves(args.restart,model)
    schedule = optax.warmup_cosine_decay_schedule(args.learning_rate*.03,args.learning_rate,
        min(250,(args.pretrain+args.physics_steps)//8),args.pretrain+args.physics_steps,args.learning_rate*.08)
    optim = optax.chain(optax.clip_by_global_norm(1.0),optax.adamw(schedule,weight_decay=1e-5))
    opt_state = optim.init(eqx.filter(model,eqx.is_array))

    @eqx.filter_jit
    def train_step(model, state, case, time_indices, physics_enabled):
        clocks = times[time_indices]

        def per_shape(model, case):
            target = case["native_coefficients"][time_indices]
            field = lambda clock: predict(model,case,clock,frequency,terminal,offset,scale)
            if physics_enabled:
                values, derivative = jax.jvp(field,(clocks,),(jnp.ones_like(clocks),))
                residual = loss_physics(values,derivative,target,case,physical)
            else:
                values, residual = field(clocks), jnp.asarray(0.)
            data_term = loss_data(values,target,case)
            return data_term,residual

        def objective(model):
            data_loss, residual = jax.vmap(lambda case: per_shape(model,case))(case)
            d, r = data_loss.mean(),residual.mean()
            return d+args.physics_weight*r,(d,r)

        (value,components), gradients = eqx.filter_value_and_grad(objective,has_aux=True)(model)
        updates,state = optim.update(gradients,state,eqx.filter(model,eqx.is_array))
        return eqx.apply_updates(model,updates),state,value,components

    @eqx.filter_jit
    def validate(model, cases):
        indices = jnp.arange(0,len(times),(len(times)-1)//4)
        query = times[indices]

        def error(case):
            values = predict(model,case,query,frequency,terminal,offset,scale)
            target = case["native_coefficients"][indices]
            norm = jnp.sum(target**2) + len(indices)*case["mean"]**2*case["area"]
            return jnp.sqrt(jnp.sum((values-target)**2)/norm)
        return jax.vmap(error)(cases)

    case_count = len(native_train)
    small_train = {key: value for key,value in train.items() if key not in ("U","volumes")}
    rng = np.random.default_rng(args.seed+1)
    best = float("inf")
    best_step = None
    first_step = {}
    score_label = [row["index"] for row in native_val]
    dev_history = args.output/"native-validation.jsonl"
    meta = dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                dictionary_count=dictionary_count,condition_offset=np.asarray(offset).tolist(),
                condition_scale=np.asarray(scale).tolist(),physical=physical,
                model="geometry/time MLP with projected coordinate dictionary, stable nonlocal lift and exact mass",
                train_native_cases=[row["index"] for row in native_train],development_native_cases=score_label,
                fem_fields_used=False)
    (args.output/"config.json").write_text(json.dumps(meta,indent=2)+"\n")
    for step in range(1,args.pretrain+args.physics_steps+1):
        physics_enabled = step > args.pretrain
        batch = args.physics_batch if physics_enabled else args.batch
        nt = args.physics_times if physics_enabled else args.time_batch
        values = train if physics_enabled else small_train
        ids = jnp.asarray(rng.integers(case_count,size=batch,dtype=np.int32))
        time_ids = jnp.asarray(rng.integers(1,len(times),size=nt,dtype=np.int32))
        data = {k:v[ids] for k,v in values.items()}
        should_measure = physics_enabled not in first_step
        if should_measure:
            phase_start = time.perf_counter()
        model,opt_state,total,components = train_step(model,opt_state,data,time_ids,physics_enabled)
        if should_measure:
            total.block_until_ready()
            first_step[physics_enabled] = time.perf_counter()-phase_start
            print("compiled first step",physics_enabled,first_step[physics_enabled],
                  jax.devices()[0].memory_stats(),flush=True)
        if step==1 or step==args.pretrain or step%args.evaluate_every==0 or step==args.pretrain+args.physics_steps:
            errors = np.asarray(validate(model,val))
            record = dict(step=step,phase_data_loss=float(components[0]),
                phase_physics_loss=float(components[1]),objective=float(total),
                native_development_equal_area={str(index):float(error)
                                              for index,error in zip(score_label,errors,strict=True)},
                native_development_mean=float(errors.mean()),elapsed_seconds=time.perf_counter()-start,
                gpu_memory=jax.devices()[0].memory_stats())
            if not all(np.isfinite([record["objective"],record["native_development_mean"]])):
                raise ValueError(f"Nonfinite PINO at step {step}")
            if physics_enabled and errors.mean()<best:
                best, best_step = float(errors.mean()),step
                eqx.tree_serialise_leaves(args.output/"best-native.eqx",model)
            with dev_history.open("a") as stream:
                stream.write(json.dumps(record,allow_nan=False)+"\n")
            print(json.dumps({k:v for k,v in record.items() if k!="gpu_memory"}),flush=True)
    eqx.tree_serialise_leaves(args.output/"final.eqx",model)
    summary = dict(status="passed",step=step,best_native_step=best_step,best_native_mean=best,
                   elapsed_seconds=time.perf_counter()-start,gpu_memory=jax.devices()[0].memory_stats(),
                   phase_compile_seconds=first_step)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(summary,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--restart",type=Path)
    for key in ("width","depth","seed","time-frequencies","pretrain","physics-steps","batch",
                "physics-batch","time-batch","physics-times","evaluate-every"):
        parser.add_argument("--"+key,type=int,required=True)
    for key in ("learning-rate","physics-weight"):
        parser.add_argument("--"+key,type=float,required=True)
    run(parser.parse_args())
