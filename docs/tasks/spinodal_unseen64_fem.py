"""Frozen unseen-geometry FEM acceptance; sequential FEniCS and JAX phases."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import time

from ml_collections import ConfigDict
import numpy as np


DRAWS=tuple(range(2000000,2000064))
TRAIN=Path('reports/spinodal-online-cold-jvp-20261129')
MODEL_SHA='8828f8ccf66d56c5351525533a0bf0507ee27ffbdefbfd4497c7c8e3bfa498ee'


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def identity(holes):
    return tuple(sorted(tuple(row) for row in np.asarray(holes,dtype=float)))


def freeze(root):
    from docs.tasks.spinodal_compact_online import compact_input
    from examples.confined_ch2d.operator_online import sample_geometry
    root.mkdir(parents=True,exist_ok=False)
    meta=read(TRAIN/'fine/config.json')
    config=read(Path(meta['config_source']))
    checkpoint=TRAIN/'fine/model-34000.eqx'
    if digest(checkpoint)!=MODEL_SHA:
        raise ValueError('The previously selected model changed')
    shutil.copyfile(checkpoint,root/'model.eqx')
    write(root/'physics-config.json',config)
    prior=Path(meta['bank']);manifest=read(prior/'manifest.json')
    excluded=set()
    for row in manifest['records']:
        with np.load(prior/f"case-{row['index']}.npz",allow_pickle=False) as data:
            excluded.add(identity(data['holes']))
    for label in ('coarse','fine'):
        for line in (TRAIN/label/'online_inputs.jsonl').read_text().splitlines():
            excluded.add(identity(json.loads(line)['holes']))
    validation=read(TRAIN/'native-validation/manifest.json')
    excluded.update(identity(row['holes']) for row in validation['cases'])
    excluded.add(identity(config['geometry']['holes']))
    cases=[]
    c=ConfigDict(config)
    for index in DRAWS:
        holes=sample_geometry(c,index)
        key=identity(holes)
        if key in excluded or any(identity(row['holes'])==key for row in cases):
            raise ValueError(f'Geometry overlaps training/selection or the cohort: {index}')
        cases.append(dict(index=index,holes=holes.tolist(),input=f'inputs/case-{index}.npz'))
    request=dict(status='frozen',utc=datetime.now(timezone.utc).isoformat(),draws=DRAWS,cases=cases,
        checkpoint=str(root/'model.eqx'),checkpoint_sha256=MODEL_SHA,source_checkpoint=str(checkpoint),
        train_run=str(TRAIN/'fine'),excluded_geometry_identities=len(excluded),
        exclusion_sources=[str(prior/'manifest.json'),str(TRAIN/'coarse/online_inputs.jsonl'),
                           str(TRAIN/'fine/online_inputs.jsonl'),str(TRAIN/'native-validation/manifest.json')],
        identity_check='Exact physical hole tuples, invariant under hole permutation',
        role='New acceptance only; no training or checkpoint/parameter selection',
        query='Gmsh h=0.035 triangle centroids, unchanged physical queries across all reference refinements',
        physical_times=np.linspace(0,c.physical.terminal_time,c.reference.snapshots).tolist(),
        mesh_ladder=[.035,.025,.018,.013],time_steps=[.0025,.00125],
        thresholds=dict(phase=.01,chemical_positive=.05,mass=1e-8,energy_increase=1e-8),
        statistics=dict(quantile_method='linear',bootstrap_seed=20261129,bootstrap_replicates=20000),
        workers=8,model_updated=False,all_cases_retained=True)
    write(root/'cohort-freeze.json',request)
    sources=['docs/tasks/spinodal_unseen64_fem.py','docs/tasks/spinodal_compact_online.py',
             'docs/tasks/spinodal_cartesian_nonlocal.py','docs/tasks/spinodal_direct_solve.py',
             'examples/confined_ch2d/operator_online.py','examples/confined_ch2d/operator_training.py',
             'examples/confined_ch2d/solver.py','examples/confined_ch2d/geometry.py',
             'examples/confined_ch2d/problem.py','examples/confined_ch2d/operator_problem.py']
    for name in sources:
        target=root/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(name,target)
    write(root/'source-hashes.json',{name:digest(Path(name)) for name in sources})
    (root/'inputs').mkdir()
    for row in cases:
        data,record=compact_input(config,row['index'])
        np.testing.assert_array_equal(record['holes'],row['holes'])
        np.savez_compressed(root/row['input'],**data,holes=np.asarray(row['holes']))
        row.update(input_sha256=digest(root/row['input']),graph_record=record)
    write(root/'inputs-manifest.json',dict(status='passed',cases=cases))
    print('Frozen independent inputs:',len(cases),flush=True)


def norm(candidate,reference,weights):
    if candidate.shape!=reference.shape or np.any(weights<=0) or not np.isfinite(candidate).all() or not np.isfinite(reference).all():
        raise ValueError('Matching finite fields and positive weights required')
    denominator=np.sum(reference**2*weights,axis=-1)
    if np.any(denominator<=0):
        raise ValueError('Reference norms must be positive')
    numerator=np.sum((candidate-reference)**2*weights,axis=-1)
    return dict(pooled=float(np.sqrt(numerator.sum()/denominator.sum())),
                by_time=np.sqrt(numerator/denominator).tolist())


def reference_checks(coarse,time_coarse,fine,volumes):
    checks={}
    for name,other in (('space',coarse),('time',time_coarse)):
        for field,start,label in (('phi',0,'phase'),('mu',1,'chemical_positive')):
            score=norm(other[field][start:],fine[field][start:],volumes)
            checks[name+'_'+label]=max(score['by_time'])
            checks[name+'_'+label+'_pooled']=score['pooled']
        checks[name+'_phase_equal_query_pooled']=norm(other['phi'],fine['phi'],np.ones(len(volumes)))['pooled']
    checks['mass_drift']=float(np.max(np.abs(fine['mass']-fine['mass'][0])))
    checks['energy_increase']=max(0.,float(np.diff(fine['energy']).max()))
    return checks


def gate(checks,thresholds):
    return (max(checks['space_phase'],checks['time_phase'])<thresholds['phase']
        and max(checks['space_chemical_positive'],checks['time_chemical_positive'])<thresholds['chemical_positive']
        and checks['mass_drift']<thresholds['mass'] and checks['energy_increase']<thresholds['energy_increase'])


def fem_case(job):
    from examples.confined_ch2d.geometry import create_mesh,quadrature
    from examples.confined_ch2d.solver import fem
    root,index=job;root=Path(root);request=read(root/'cohort-freeze.json')
    row=next(row for row in request['cases'] if row['index']==index)
    c=ConfigDict(read(root/'physics-config.json'));c.geometry.holes=row['holes']
    output=root/'fem'/str(index);output.mkdir(parents=True,exist_ok=False)
    c.reference.root=str(output)
    start=time.perf_counter()
    vertices,cells=create_mesh(c,.035,output/'queries.xdmf')
    points,volumes=quadrature(vertices,cells)
    np.savez_compressed(output/'queries.npz',points=points,volumes=volumes,holes=row['holes'],mesh_points=vertices,mesh_cells=cells)
    def solve(h,dt,tag):
        result=fem(c,h,dt,points,tag)
        if result['phi'].shape!=(len(request['physical_times']),len(points)):
            raise ValueError('Unexpected FEM shape')
        if any(not np.isfinite(result[key]).all() for key in ('phi','mu','mass','energy')):
            raise ValueError('Nonfinite FEM output')
        print('FEM',index,tag,result['seconds'],flush=True)
        return result
    previous=solve(request['mesh_ladder'][0],request['time_steps'][1],'space-0')
    attempts=[]
    for level,h in enumerate(request['mesh_ladder'][1:]):
        time_coarse=solve(h,request['time_steps'][0],f'time-{level}')
        fine=solve(h,request['time_steps'][1],f'fine-{level}')
        checks=reference_checks(previous,time_coarse,fine,volumes)
        attempt=dict(mesh_sizes=request['mesh_ladder'][level:level+2],checks=checks,
                     resolution={name:{key:sol[key] for key in ('vertices','dofs','seconds')}
                                 for name,sol in (('space_coarse',previous),('time_coarse',time_coarse),('fine',fine))})
        attempts.append(attempt);write(output/'attempts.json',attempts)
        if gate(checks,request['thresholds']):
            target=output/'reference.npz'
            np.savez_compressed(target,points=points,volumes=volumes,holes=row['holes'],time=request['physical_times'],
                **{key:fine[key] for key in ('phi','mu','mass','energy')})
            result=dict(index=index,status='passed',file=str(target.relative_to(root)),sha256=digest(target),
                        attempts=attempts,checks=checks,seconds=time.perf_counter()-start)
            write(output/'report.json',result);return result
        t=request['thresholds']
        if (checks['time_phase']>=t['phase'] or checks['time_chemical_positive']>=t['chemical_positive']
                or checks['mass_drift']>=t['mass'] or checks['energy_increase']>=t['energy_increase']):
            raise ValueError(f'Time/physical reference failure at {index}: {checks}')
        previous=fine
    raise ValueError(f'Spatial mesh ladder exhausted at {index}; retain the case and all failed attempts')


def solve_cohort(root):
    occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if occupied:
        raise RuntimeError('FEM requires no concurrent JAX GPU work: '+occupied)
    request=read(root/'cohort-freeze.json')
    if request['draws']!=list(DRAWS) or digest(root/'model.eqx')!=MODEL_SHA:
        raise ValueError('Frozen cohort or model changed')
    start=time.perf_counter();rows={}
    with ProcessPoolExecutor(max_workers=request['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(fem_case,(str(root),index)) for index in DRAWS]
        for future in as_completed(futures):
            row=future.result();rows[row['index']]=row
            write(root/'fem-manifest.json',dict(status='running',cases=[rows[i] for i in sorted(rows)]))
            print('PASSED',len(rows),'/',len(DRAWS),row['index'],row['checks'],flush=True)
    write(root/'fem-manifest.json',dict(status='passed',cases=[rows[i] for i in DRAWS],wall_seconds=time.perf_counter()-start))


def statistics(errors,settings):
    values=np.asarray(errors,dtype=float)
    if values.shape!=(64,) or not np.isfinite(values).all():
        raise ValueError('All64 finite geometry errors required')
    rng=np.random.default_rng(settings['bootstrap_seed'])
    means=np.mean(values[rng.integers(0,len(values),size=(settings['bootstrap_replicates'],len(values)))],axis=1)
    return dict(count=len(values),mean=float(values.mean()),median=float(np.median(values)),
                sample_sd=float(values.std(ddof=1)),p90=float(np.quantile(values,.90,method=settings['quantile_method'])),
                p95=float(np.quantile(values,.95,method=settings['quantile_method'])),worst=float(values.max()),
                below_five=int(np.sum(values<.05)),fraction_below_five=float(np.mean(values<.05)),
                mean_bootstrap95=np.quantile(means,[.025,.975]).tolist())


def evaluate(root):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from examples.confined_ch2d.operator_training import build_network,fields,query_phase
    from docs.tasks.spinodal_direct_analysis import clearances,regions
    fem=read(root/'fem-manifest.json');request=read(root/'cohort-freeze.json')
    if fem['status']!='passed' or [r['index'] for r in fem['cases']]!=list(DRAWS):
        raise ValueError('All64 independently qualified FEM cases required')
    if digest(root/'model.eqx')!=MODEL_SHA:
        raise ValueError('The model must remain frozen')
    c=ConfigDict(read(root/'physics-config.json'))
    jax.config.update('jax_enable_x64',True);jax.config.update('jax_default_matmul_precision','highest')
    model=eqx.tree_deserialise_leaves(root/'model.eqx',build_network(c,jax.random.split(jax.random.key(c.train.seed),3)[0]))
    nquery=max(len(arrays(root/r['file'])['points']) for r in fem['cases'])
    predict=eqx.filter_jit(lambda data,query,times:query_phase(model,data,query,times,c))
    grid_predict=eqx.filter_jit(lambda data,times:fields(model,data,times,c)[...,0])
    inputs=read(root/'inputs-manifest.json');rows=[];start=time.perf_counter()
    (root/'predictions').mkdir(exist_ok=False)
    for record in fem['cases']:
        index=record['index'];source=next(row for row in inputs['cases'] if row['index']==index)
        if digest(root/record['file'])!=record['sha256'] or digest(root/source['input'])!=source['input_sha256']:
            raise ValueError('Reference or prescribed inputs changed')
        case=arrays(root/source['input']);reference=arrays(root/record['file'])
        np.testing.assert_array_equal(case['holes'],reference['holes'])
        data={key:jnp.asarray(value,dtype=jnp.int32 if key=='neighbors' else jnp.float32)
              for key,value in case.items() if key!='holes'}
        query=np.pad(reference['points'],((0,nquery-len(reference['points'])),(0,0)),mode='edge')
        clocks=jnp.asarray(reference['time'],dtype=jnp.float32)
        phi=np.asarray(predict(data,jnp.asarray(query,dtype=jnp.float32),clocks))[:,:len(reference['points'])]
        grid=np.asarray(grid_predict(data,clocks),dtype=float)
        volume=case['volumes'];coeff=case['coefficients'];nb=case['neighbors']
        lap=np.einsum('tnk,nk->tn',grid[:,:,None]-grid[:,nb],coeff)
        energy=(.25*c.physical.beta*(grid**2-1)**2+.5*c.physical.epsilon**2*grid*lap)@volume
        mass=float(np.max(np.abs((grid-grid[:1])@volume)))
        if mass>2e-6:
            raise ValueError(f'Weighted mass projection failed: {index} {mass}')
        masks=regions(*clearances(reference['points'],reference['holes'],c.geometry.to_dict()))
        row=dict(index=index,phase=norm(phi,reference['phi'],np.ones(len(reference['points']))),
                 regions={key:norm(phi[:,mask],reference['phi'][:,mask],reference['volumes'][mask]) for key,mask in masks.items()},
                 mass_drift=mass,graph_energy=energy.tolist(),energy_max_increase=max(0.,float(np.diff(energy).max())))
        file=root/'predictions'/f'case-{index}.npz'
        np.savez_compressed(file,phi=phi,fem=reference['phi'],points=reference['points'],volumes=reference['volumes'],
                            holes=reference['holes'],time=reference['time'])
        row.update(file=str(file.relative_to(root)),sha256=digest(file));rows.append(row)
        print('EVAL',index,row['phase']['pooled'],flush=True)
    result=dict(status='passed',role=request['role'],cohort=str(root/'cohort-freeze.json'),checkpoint_sha256=MODEL_SHA,
                metric='Per-geometry equal-query phase space-time relative L2, then across-geometry statistics',
                statistics=statistics([row['phase']['pooled'] for row in rows],request['statistics']),
                rows=rows,device=jax.devices()[0].device_kind,evaluation_seconds=time.perf_counter()-start,
                original_six=read(Path('artifacts/spinodal_online_cold_multilevel_results.json'))['endpoints']['native-selected'])
    write(root/'results.json',result)
    print('RESULT',result['statistics'],flush=True)


def verify(root):
    result=read(root/'results.json');request=read(root/'cohort-freeze.json');fem=read(root/'fem-manifest.json')
    inputs=read(root/'inputs-manifest.json')
    if [r['index'] for r in result['rows']]!=list(DRAWS) or digest(root/'model.eqx')!=MODEL_SHA:
        raise ValueError('Incorrect independent cohort/model')
    for name,sha in read(root/'source-hashes.json').items():
        if digest(Path(name))!=sha:
            raise ValueError('Numerical source changed: '+name)
    for row,reference,source in zip(result['rows'],fem['cases'],inputs['cases'],strict=True):
        assert row['index']==reference['index']==source['index']
        fields=arrays(root/row['file']);target=arrays(root/reference['file'])
        for key in ('points','volumes','holes','time'):
            np.testing.assert_array_equal(fields[key],target[key])
        np.testing.assert_array_equal(fields['fem'],target['phi'])
        np.testing.assert_allclose(norm(fields['phi'],target['phi'],np.ones(len(target['points'])))['pooled'],row['phase']['pooled'],rtol=0,atol=1e-12)
        if digest(root/row['file'])!=row['sha256'] or not gate(reference['checks'],request['thresholds']):
            raise ValueError('Field hash or reference qualification failed')
    np.testing.assert_equal(statistics([row['phase']['pooled'] for row in result['rows']],request['statistics']),result['statistics'])
    write(root/'independent-audit.json',dict(status='passed',cases=64,checkpoint_sha256=MODEL_SHA,
        raw_errors_recomputed=True,all_reference_gates_rechecked=True,no_training_or_selection=True))
    shutil.copyfile(root/'results.json','artifacts/spinodal_unseen64_fem_results.json')
    print('Independent64-case raw-field audit passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','fem','evaluate','verify'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    {'freeze':freeze,'fem':solve_cohort,'evaluate':evaluate,'verify':verify}[args.action](args.output)
