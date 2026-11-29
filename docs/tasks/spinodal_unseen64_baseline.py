"""Predeclared historical fixed-pool endpoint on the same unseen64 FEM cohort."""

import argparse
from datetime import datetime,timezone
from pathlib import Path
import shutil

from ml_collections import ConfigDict
import numpy as np

from docs.tasks.spinodal_unseen64_fem import arrays,digest,DRAWS,MODEL_SHA,norm,read,statistics,write


def freeze(root):
    if (root/'results.json').exists():
        raise ValueError('Freeze the historical endpoint before any unseen64 model score')
    old=read(Path('artifacts/spinodal_compact_cold_jvp_results.json'))['checkpoints']['final-endpoint']
    audit=read(Path(old['report']));meta=read(Path(audit['run'])/'config.json')
    config=read(Path(meta['config_source']));current=read(root/'physics-config.json')
    for key in ('physical','initial'):
        if config[key]!=current[key]:
            raise ValueError('Historical baseline changed '+key)
    if config['arch']['width']!=256 or meta['graph']!=dict(kind='cartesian',spacing=.012,delta=.016,order=32):
        raise ValueError('Require the declared width256 fine-graph fixed40k endpoint')
    path=Path(old['checkpoint'])
    if digest(path)!=old['sha256'] or old['step']!=40000:
        raise ValueError('Historical fixed-final checkpoint changed')
    output=root/'baseline-fixed40k';output.mkdir(exist_ok=False)
    shutil.copyfile(path,output/'model.eqx');write(output/'physics-config.json',config)
    write(output/'freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),source_checkpoint=str(path),
        checkpoint_sha256=old['sha256'],step=40000,source_run=audit['run'],graph=meta['graph'],
        role='Fixed historical endpoint control; never selected by the new64 results',
        comparison='Width256 fixed fine-only cold versus width384 rolling coarse-to-fine cold; combined changes',
        source=str(Path(__file__).relative_to(Path.cwd())),source_sha256=digest(Path(__file__)),
        paired_statistics='Mean(old error minus current error),20000 paired geometry bootstrap resamples,seed20261129'))
    print('Historical fixed40k baseline frozen',old['sha256'],flush=True)


def evaluate(root):
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from examples.confined_ch2d.operator_training import build_network,query_phase,fields
    if not (root/'acceptance-complete').is_file():
        raise ValueError('Wait for all independent FEM processes and primary model audit to finish')
    output=root/'baseline-fixed40k';frozen=read(output/'freeze.json')
    if digest(output/'model.eqx')!=frozen['checkpoint_sha256'] or digest(Path(__file__))!=frozen['source_sha256']:
        raise ValueError('Baseline model or evaluation source changed')
    current=read(root/'results.json');request=read(root/'cohort-freeze.json');fem=read(root/'fem-manifest.json')
    if current['checkpoint_sha256']!=MODEL_SHA or [r['index'] for r in current['rows']]!=list(DRAWS):
        raise ValueError('Require the complete frozen primary result')
    c=ConfigDict(read(output/'physics-config.json'))
    jax.config.update('jax_enable_x64',True);jax.config.update('jax_default_matmul_precision','highest')
    model=eqx.tree_deserialise_leaves(output/'model.eqx',build_network(c,jax.random.split(jax.random.key(c.train.seed),3)[0]))
    nquery=max(len(arrays(root/row['file'])['points']) for row in fem['cases'])
    predict=eqx.filter_jit(lambda data,query,times:query_phase(model,data,query,times,c))
    grid_predict=eqx.filter_jit(lambda data,times:fields(model,data,times,c)[...,0])
    inputs=read(root/'inputs-manifest.json');rows=[]
    (output/'predictions').mkdir(exist_ok=False)
    for reference,source,now in zip(fem['cases'],inputs['cases'],current['rows'],strict=True):
        index=reference['index']
        if index!=source['index'] or index!=now['index']:
            raise ValueError('Paired geometry ordering changed')
        case=arrays(root/source['input']);target=arrays(root/reference['file']);primary=arrays(root/now['file'])
        if digest(root/reference['file'])!=reference['sha256'] or digest(root/source['input'])!=source['input_sha256']:
            raise ValueError('Frozen common inputs/reference changed')
        np.testing.assert_array_equal(case['holes'],target['holes'])
        for key in ('points','volumes','holes','time'):
            np.testing.assert_array_equal(primary[key],target[key])
        np.testing.assert_array_equal(primary['fem'],target['phi'])
        data={key:jnp.asarray(value,dtype=jnp.int32 if key=='neighbors' else jnp.float32)
              for key,value in case.items() if key!='holes'}
        query=np.pad(target['points'],((0,nquery-len(target['points'])),(0,0)),mode='edge')
        clocks=jnp.asarray(target['time'],dtype=jnp.float32)
        phi=np.asarray(predict(data,jnp.asarray(query,dtype=jnp.float32),clocks))[:,:len(target['points'])]
        grid=np.asarray(grid_predict(data,clocks),dtype=float)
        mass=float(np.max(np.abs((grid-grid[:1])@case['volumes'])))
        if mass>2e-6:
            raise ValueError(f'Historical mass projection failed: {index}')
        score=norm(phi,target['phi'],np.ones(len(target['points'])))
        file=output/'predictions'/f'case-{index}.npz'
        np.savez_compressed(file,phi=phi,fem=target['phi'],points=target['points'],volumes=target['volumes'],
                            holes=target['holes'],time=target['time'])
        saved=arrays(file)
        np.testing.assert_allclose(norm(saved['phi'],saved['fem'],np.ones(len(saved['points'])))['pooled'],score['pooled'],rtol=0,atol=1e-12)
        rows.append(dict(index=index,phase=score,current_error=now['phase']['pooled'],mass_drift=mass,
                         file=str(file.relative_to(root)),sha256=digest(file)))
        print('BASELINE',index,score['pooled'],flush=True)
    baseline=statistics([row['phase']['pooled'] for row in rows],request['statistics'])
    write(output/'results.json',dict(status='passed',freeze=frozen,statistics=baseline,rows=rows))
    differences=np.array([row['phase']['pooled']-row['current_error'] for row in rows])
    rng=np.random.default_rng(request['statistics']['bootstrap_seed'])
    means=differences[rng.integers(0,64,size=(request['statistics']['bootstrap_replicates'],64))].mean(axis=1)
    comparison=dict(status='passed',cohort=str(root/'cohort-freeze.json'),count=64,
        current=current['statistics'],baseline_fixed40k=baseline,
        paired_gain=dict(mean=float(differences.mean()),mean_bootstrap95=np.quantile(means,[.025,.975]).tolist(),
                         improved=int(np.sum(differences>0)),worsened=int(np.sum(differences<0))),
        baseline_freeze=str(output/'freeze.json'),primary_model_sha256=MODEL_SHA,
        scope=frozen['comparison'],rows=rows)
    write(root/'comparison.json',comparison)
    shutil.copyfile(root/'comparison.json','artifacts/spinodal_unseen64_fem_comparison.json')
    print('COMPARISON',baseline,comparison['paired_gain'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','evaluate'))
    parser.add_argument('--study',type=Path,required=True)
    args=parser.parse_args();{'freeze':freeze,'evaluate':evaluate}[args.action](args.study)
