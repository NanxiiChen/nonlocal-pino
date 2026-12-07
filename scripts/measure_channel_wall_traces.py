"""Matched continuous normal derivatives on the two physical channel sidewalls."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
from ml_collections import ConfigDict

from scripts.compare_channel_wall_training import digest, read, write_json


N = 512
TIMES = np.array([.5,1.5,3.,4.5,6.])


def await_final(study):
    while True:
        with (study/'execution.jsonl').open() as log:
            events = [json.loads(line) for line in log if line.endswith('\n')]
        training = [e for e in events if e['stage'] == 'training']
        if training and training[-1]['status'] == 'completed':
            return
        if training and training[-1]['status'] == 'failed':
            raise RuntimeError(f"Training terminated with {training[-1]}")
        if training and not Path(f"/proc/{training[-1]['pid']}").exists():
            # Give the owner an opportunity to append the final status.
            time.sleep(2)
            with (study/'execution.jsonl').open() as log:
                latest = [json.loads(line) for line in log if line.endswith('\n')]
            if latest == events:
                raise RuntimeError('The recorded training process exited without a completion event')
        time.sleep(30)


def measure(study, arm):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from examples.channel_nsch2d.network import build_network, encode, potentials
    from examples.channel_nsch2d.problem import boundary
    from scripts.render_channel_prediction_extension import encoder_data

    if os.environ.get('JAX_PLATFORMS') != 'cpu' or jax.default_backend() != 'cpu':
        raise RuntimeError('Set JAX_PLATFORMS=cpu for the independent diagnostic')
    before = read(study/'preflight.json')
    baseline = Path(before['baseline'])
    run = baseline if arm == 'explicit' else study/'training'
    c, b = (ConfigDict(read(path/'config.json')) for path in (run,baseline))
    checkpoint = run/'model_final.eqx'
    ck_hash = digest(checkpoint)
    if (read(run/'summary.json')['status'] != 'completed' or c.train.iterations != 20000
            or c.train.seed != 42 or c.train.compute_dtype != 'float32'
            or any(c[key] != b[key] for key in ('physical','geometry','reference','sample','arch','initial'))
            or ('phase_diffusion' in c) != (arm == 'natural') or 'boundary_sampling' in c):
        raise ValueError('Expected the matched seed-42 final 20k run')
    if arm == 'explicit' and ck_hash != before['baseline_checkpoint_sha256']:
        raise ValueError('Published checkpoint checksum changed')
    gate = read(Path(c.reference.root)/'reference-validation.json')
    if gate['status'] != 'passed':
        raise ValueError('Unqualified development reference')
    with np.load(gate['reference']) as f, np.load(run/'prediction.npz') as saved:
        amplitudes = f['amplitudes']
        np.testing.assert_array_equal(amplitudes,saved['amplitudes'])
    inputs = encoder_data(amplitudes,c)
    with np.load(run/'evaluation_inputs.npz') as original:
        for key,value in inputs.items():
            np.testing.assert_array_equal(original[key],value.astype('float32'))
    # Change only the diagnostic boundary quadrature. Inputs above retain the
    # original 48 samples per side used by the trained geometry encoder.
    query_config = ConfigDict(c.to_dict())
    query_config.sample.boundary_points = N
    row, ds = boundary(amplitudes,query_config)
    xy, normal, ds = row[:2*N,:2],row[:2*N,2:4],ds[:2*N]
    np.testing.assert_allclose(np.linalg.norm(normal,axis=1),1.,atol=2e-15,rtol=0)
    old_x = inputs['boundary'][:c.sample.boundary_points,0]
    if np.any(np.isclose(xy[:N,0,None],old_x[None,:],rtol=0,atol=1e-10)):
        raise ValueError('Diagnostic and training wall coordinates overlap')

    jax.config.update('jax_enable_x64',False)
    jax.config.update('jax_default_matmul_precision',c.train.matmul_precision)
    key,_ = jax.random.split(jax.random.PRNGKey(c.train.seed))
    net = eqx.tree_deserialise_leaves(checkpoint,build_network(c,key))
    data = {k:jnp.asarray(v,dtype=jnp.float32) for k,v in inputs.items()}
    context = eqx.filter_jit(encode)(net,data)
    ts = jnp.asarray(TIMES,dtype=jnp.float32)

    @eqx.filter_jit
    def jvp(net,ctx,points,directions):
        return jax.jvp(lambda x:potentials(net,ctx,x,ts,data['amplitudes'],c)[...,:2],
                       (points,),(directions,))[1]

    def evaluate(points,directions):
        return np.asarray(jvp(net,context,jnp.asarray(points,dtype=jnp.float32),
                              jnp.asarray(directions,dtype=jnp.float32)),dtype=np.float64)

    dn = np.concatenate([evaluate(xy[i:i+64],normal[i:i+64]) for i in range(0,len(xy),64)],axis=1)
    if not np.isfinite(dn).all() or dn.shape != (len(TIMES),2*N,2):
        raise ValueError('Invalid normal derivative trace')
    # Independently compose two Cartesian JVPs on both walls.
    indices = np.linspace(0,len(xy)-1,16).astype(int)
    dx = evaluate(xy[indices],np.broadcast_to([1.,0.],(len(indices),2)))
    dy = evaluate(xy[indices],np.broadcast_to([0.,1.],(len(indices),2)))
    composed = dx*normal[None,indices,0,None]+dy*normal[None,indices,1,None]
    np.testing.assert_allclose(composed,dn[:,indices],rtol=8e-4,atol=4e-5)

    def row_stats(which,sl):
        # Reduce signed derivatives with arc length, then take the square root.
        t_mean = np.average(dn[:,sl,:]**2,weights=ds[sl],axis=1)
        values = list(zip(TIMES.tolist(),np.sqrt(t_mean),strict=True))
        values.append(('equal_times',np.sqrt(t_mean.mean(axis=0))))
        return [dict(arm=arm,wall=which,time=t,arc_length=float(ds[sl].sum()),
                     rms_dn_phi=float(r[0]),rms_dn_mu=float(r[1]),rms_diffusive_flux=float(c.physical.mobility*r[1]))
                for t,r in values]

    rows = (row_stats('lower',slice(0,N))+row_stats('upper',slice(N,2*N))
            +row_stats('both',slice(0,2*N)))
    output = study/'wall-traces'
    trace = output/f'{arm}-trace.npz'
    np.savez_compressed(trace,xy=xy,outward_normals=normal,ds=ds,times=TIMES,
                        amplitudes=amplitudes,normal_phi=dn[...,0],normal_mu=dn[...,1])
    report = dict(arm=arm,run=str(run),checkpoint=str(checkpoint),checkpoint_sha256=ck_hash,
                  reference=str(gate['reference']),reference_sha256=digest(gate['reference']),
                  query='512 midpoint abscissae per physical wall, independent of the 48 encoder/collocation abscissae',
                  method='JVP along the physical outward unit normal with fixed geometry encoder context',
                  aggregate='sqrt(sum(ds * derivative^2) / sum(ds)); equal_times equally weights the five stated times',
                  times=TIMES.tolist(),mobility=c.physical.mobility,field_precision='FP32',reduction_precision='FP64',
                  max_cartesian_composition_gap=float(np.max(np.abs(composed-dn[:,indices]))),
                  pointwise_archive=str(trace),pointwise_sha256=digest(trace),rows=rows)
    write_json(output/f'{arm}.json',report)
    if arm == 'natural':
        prior = read(output/'explicit.json')
        with np.load(prior['pointwise_archive']) as p:
            for key, current in [('xy',xy),('outward_normals',normal),('ds',ds),('times',TIMES),('amplitudes',amplitudes)]:
                np.testing.assert_array_equal(p[key],current)
        paired = prior['rows']+rows
        with (output/'paired.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
    return rows[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--arm',choices=('explicit','natural'),required=True)
    parser.add_argument('--wait',action='store_true',help='Wait for owner-confirmed training completion')
    args = parser.parse_args()
    output = args.study/'wall-traces'
    output.mkdir(exist_ok=True)
    status = output/f'{args.arm}-status.json'
    try:
        if args.wait:
            write_json(status,dict(state='waiting_for_training',pid=os.getpid()))
            await_final(args.study)
        write_json(status,dict(state='evaluating',pid=os.getpid()))
        result = measure(args.study,args.arm)
    except Exception as exc:
        write_json(status,dict(state='failed',exception=repr(exc)))
        raise
    write_json(status,dict(state='completed',result=result))
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
