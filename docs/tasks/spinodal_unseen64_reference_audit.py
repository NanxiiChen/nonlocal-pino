"""Recompute every accepted FEM refinement from retained raw trajectories."""

import argparse
from pathlib import Path
import time

import numpy as np

from docs.tasks.spinodal_local_reference import relative
from docs.tasks.spinodal_unseen64_fem import arrays,digest,DRAWS,gate,read,write


def audit(root):
    start=time.perf_counter();request=read(root/'cohort-freeze.json');manifest=read(root/'fem-manifest.json')
    if manifest['status']!='passed' or [row['index'] for row in manifest['cases']]!=list(DRAWS):
        raise ValueError('All64 completed references required for raw refinement audit')
    rows=[]
    for record,frozen in zip(manifest['cases'],request['cases'],strict=True):
        index=record['index'];folder=root/'fem'/str(index);level=len(record['attempts'])-1
        coarse_name='space-0' if level==0 else f'fine-{level-1}'
        files=[folder/(name+'-fields.npz') for name in (coarse_name,f'time-{level}',f'fine-{level}')]
        coarse,time_coarse,fine=[arrays(path) for path in files]
        reference=arrays(root/record['file']);query=arrays(folder/'queries.npz')
        for key in ('points','volumes','holes'):
            np.testing.assert_array_equal(reference[key],query[key])
        np.testing.assert_array_equal(reference['holes'],frozen['holes'])
        np.testing.assert_array_equal(reference['time'],request['physical_times'])
        for solution in (coarse,time_coarse,fine):
            np.testing.assert_array_equal(solution['points'],query['points'])
        for key in ('phi','mu','mass','energy'):
            np.testing.assert_array_equal(reference[key],fine[key])
        values={};weights=query['volumes']
        for label,other in (('space',coarse),('time',time_coarse)):
            for field,first,name in (('phi',0,'phase'),('mu',1,'chemical_positive')):
                values[label+'_'+name]=max(relative(a,b,weights) for a,b in zip(other[field][first:],fine[field][first:],strict=True))
                values[label+'_'+name+'_pooled']=relative(other[field][first:],fine[field][first:],weights)
            values[label+'_phase_equal_query_pooled']=relative(other['phi'],fine['phi'],np.ones(len(weights)))
        values['mass_drift']=float(np.max(np.abs(fine['mass']-fine['mass'][0])))
        values['energy_increase']=max(0.,float(np.diff(fine['energy']).max()))
        for name,value in values.items():
            np.testing.assert_allclose(value,record['checks'][name],rtol=1e-10,atol=1e-12)
        if not gate(values,request['thresholds']) or digest(root/record['file'])!=record['sha256']:
            raise ValueError(f'Raw reference gate/hash failed for {index}')
        rows.append(dict(index=index,accepted_mesh_sizes=record['attempts'][-1]['mesh_sizes'],
                         checks=values,raw_paths=list(map(str,files)),raw_sha256=[digest(path) for path in files]))
    result=dict(status='passed',cases=64,method='Independent raw recomputation using the legacy validated relative norm',
        maxima={key:max(row['checks'][key] for row in rows) for key in rows[0]['checks']},
        refined_cases=[row['index'] for row in manifest['cases'] if len(row['attempts'])>1],
        rows=rows,seconds=time.perf_counter()-start)
    write(root/'reference-raw-audit.json',result)
    print('All64 raw FEM refinement/identity/physical gates independently passed',result['maxima'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    args=parser.parse_args();audit(args.study)
