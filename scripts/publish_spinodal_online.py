"""Verify and copy the completed online Spinodal study's publication assets."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(study,training,assets,output,*,field_figures):
    primary=read(study/'results.json');comparison=read(study/'comparison.json')
    frozen=read(study/'cohort-freeze.json');reference=read(study/'reference-raw-audit.json')
    audit=read(study/'independent-audit.json');control=read(study/'baseline-fixed40k/freeze.json')
    expected=list(range(2000000,2000064))
    if (primary['status']!='passed' or comparison['status']!='passed'
            or reference['status']!='passed' or audit['status']!='passed'
            or frozen['draws']!=expected or [r['index'] for r in primary['rows']]!=expected
            or [r['index'] for r in comparison['rows']]!=expected):
        raise ValueError('Require the complete frozen independent64-case result')
    for now,old in zip(primary['rows'],comparison['rows'],strict=True):
        a=np.load(study/now['file'],allow_pickle=False);b=np.load(study/old['file'],allow_pickle=False)
        for key in ('fem','points','volumes','holes','time'):
            np.testing.assert_array_equal(a[key],b[key])
        for fields,target in ((a,now['phase']['pooled']),(b,old['phase']['pooled'])):
            error=np.sqrt(np.sum((fields['phi']-fields['fem'])**2)/np.sum(fields['fem']**2))
            np.testing.assert_allclose(error,target,rtol=0,atol=1e-12)
        np.testing.assert_allclose(now['phase']['pooled'],old['current_error'],rtol=0,atol=1e-12)
        a.close();b.close()
    errors=np.array([r['phase']['pooled'] for r in primary['rows']])
    old_errors=np.array([r['phase']['pooled'] for r in comparison['rows']])
    for values,stats in ((errors,primary['statistics']),(old_errors,comparison['baseline_fixed40k'])):
        for name,value in (('mean',values.mean()),('median',np.median(values)),('p95',np.quantile(values,.95)),('worst',values.max())):
            np.testing.assert_allclose(value,stats[name],rtol=0,atol=1e-12)
        if stats['below_five']!=int(np.sum(values<.05)):
            raise ValueError('Displayed threshold count differs from raw fields')
    model=study/'model.eqx'
    if sha(model)!=frozen['checkpoint_sha256'] or primary['checkpoint_sha256']!=frozen['checkpoint_sha256']:
        raise ValueError('Published model differs from the frozen checkpoint')
    if sha(study/'baseline-fixed40k/model.eqx')!=control['checkpoint_sha256']:
        raise ValueError('Historical control differs from its frozen checkpoint')
    stage={name:read(training/name/'config.json') for name in ('coarse','fine')}
    summary={name:read(training/name/'summary.json') for name in ('coarse','fine')}
    if (stage['coarse']['initialization']['mode']!='fresh' or summary['coarse']['end_step']!=20000
            or summary['fine']['end_step']!=34000
            or any(stage[name]['derivative']!='continuous-time JAX JVP' or stage[name]['training_labels']
                   or stage[name]['fem_fields_read'] for name in stage)):
        raise ValueError('Require the completed pure nonlocal cold rolling JVP schedule')
    fields = read(field_figures/'figures.json')
    ranked = sorted(primary['rows'], key=lambda row: (row['phase']['pooled'], row['index']))
    selected = [ranked[i] for i in (0,31,63)]
    if (fields['checkpoint_sha256'] != frozen['checkpoint_sha256']
            or Path(fields['source']).resolve() != (study/'results.json').resolve()
            or fields['ranked_fields']['indices'] != [row['index'] for row in selected]
            or fields['ranked_fields']['errors'] != [row['phase']['pooled'] for row in selected]):
        raise ValueError('Ranked field figure does not match the frozen 64-case study')
    assets.mkdir(parents=True,exist_ok=True)
    specification=[
        ('fields',field_figures/'unseen64-ranked-fields',fields['pdf']['unseen64-ranked-fields.pdf']),
        ('comparison',study/'figures/unseen64-fixed-versus-rolling',read(study/'figures/comparison-figures.json')['pdf']),
        ('native_convergence',training/'figures/rolling-native-convergence',read(training/'figures/figures.json')['pdf']),
    ]
    records=[];total=0
    for kind,source,pdf_audit in specification:
        if not pdf_audit['vector'] or 'Helvetica' not in pdf_audit['fonts'] or any(x<5 or x>7 for x in pdf_audit['point_sizes']):
            raise ValueError(f'Unqualified PDF typography: {source}')
        record=dict(kind=kind,source=str(source),bytes={},sha256={},pdf_audit=pdf_audit)
        for extension in ('png','pdf'):
            src=source.with_suffix('.'+extension)
            target=assets/f'confined_ch2d_online_{kind}.{extension}'
            size=src.stat().st_size
            if size>=1024**2:
                raise ValueError(f'Asset exceeds1MiB: {src}')
            shutil.copyfile(src,target);total+=size
            record[extension]=str(target);record['bytes'][extension]=size;record['sha256'][extension]=sha(target)
        with Image.open(source.with_suffix('.png')) as picture:
            record['dimensions']=list(picture.size)
        records.append(record)
    if total>=2*1024**2:
        raise ValueError('Online Spinodal publication exceeds its separate2MiB budget')
    receipt=dict(schema='spinodal_online_publication_v1',status='passed',example='confined_ch2d',
        primary_result='artifacts/spinodal_unseen64_fem_results.json',
        comparison_result='artifacts/spinodal_unseen64_fem_comparison.json',
        training_result='artifacts/spinodal_online_cold_multilevel_results.json',
        checkpoint_sha256=frozen['checkpoint_sha256'],control_checkpoint_sha256=control['checkpoint_sha256'],
        test_ids=expected,test_geometries=[dict(index=r['index'],holes=r['holes']) for r in frozen['cases']],
        cohort_role=frozen['role'],excluded_geometry_identities=frozen['excluded_geometry_identities'],
        configuration=read(training/'fine/physics-config.json'),
        training=dict(width=384,seed=42,cold_start=True,derivative='JAX JVP',fem_training_labels=False,
                      pool_capacity=1024,refresh_size=32,refresh_every=100,
                      coarse_steps=20000,fine_steps=14000,coarse_graph=stage['coarse']['graph'],fine_graph=stage['fine']['graph'],
                      wall_seconds=read(training/'qualified-process.json')['wall_seconds'],device=summary['fine']['device']),
        primary_statistics=primary['statistics'],terminal_mean=float(np.mean([r['phase']['by_time'][-1] for r in primary['rows']])),
        control_statistics=comparison['baseline_fixed40k'],paired_gain=comparison['paired_gain'],
        reference_validation=dict(status='passed',cases=64,integrations=204,maxima=reference['maxima'],
                                  refined_cases=reference['refined_cases'],wall_seconds=read(study/'fem-manifest.json')['wall_seconds']),
        figures=records,total_bytes=total,maximum_file_bytes=1024**2,maximum_collection_bytes=2*1024**2,
        visual_review='passed',metric=primary['metric'],raw_study=str(study),
        raw_training=str(training),sensitivity=read(study/'reference-error-sensitivity.json')['summaries'],
        field_selection=fields['ranked_fields'],
        limitations=['20/64 current errors exceed5%; mean interval includes5%',
                     'Paired gain interval includes zero;34improve and30worsen',
                     'Width, geometry sampling and graph schedule change together',
                     'Native convergence shows two monitors, not64FEM tests'])
    output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='passed',pairs=len(records),bytes=total,manifest=str(output)),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','training','assets','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--field-figures',type=Path,help='Ranked field export directory (default: original study figures)')
    args=parser.parse_args()
    fields = args.field_figures if args.field_figures is not None else args.study/'figures'
    publish(args.study,args.training,args.assets,args.output,field_figures=fields)
