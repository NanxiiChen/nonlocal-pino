"""FEM resolution sensitivity of the two fixed models' paired error gap."""

import argparse
from pathlib import Path

import numpy as np

from docs.tasks.spinodal_unseen64_fem import arrays,norm,read,write


def evaluate(root):
    current=read(root/'results.json');comparison=read(root/'comparison.json');audit=read(root/'reference-raw-audit.json')
    rows=[]
    for now,old,reference in zip(current['rows'],comparison['rows'],audit['rows'],strict=True):
        assert now['index']==old['index']==reference['index']
        prediction=arrays(root/now['file']);baseline=arrays(root/old['file'])
        for key in ('points','volumes','holes','time'):
            np.testing.assert_array_equal(prediction[key],baseline[key])
        scores={}
        for name,file in zip(('space_coarse','time_coarse','fine'),reference['raw_paths'],strict=True):
            field=arrays(Path(file))
            np.testing.assert_array_equal(field['points'],prediction['points'])
            weights=np.ones(len(field['points']))
            scores[name]=dict(current=norm(prediction['phi'],field['phi'],weights)['pooled'],
                              baseline=norm(baseline['phi'],field['phi'],weights)['pooled'])
        np.testing.assert_allclose(scores['fine']['current'],now['phase']['pooled'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(scores['fine']['baseline'],old['phase']['pooled'],rtol=0,atol=1e-12)
        rows.append(dict(index=now['index'],scores=scores))
    summaries={}
    for name in ('space_coarse','time_coarse','fine'):
        current=np.array([row['scores'][name]['current'] for row in rows])
        baseline=np.array([row['scores'][name]['baseline'] for row in rows])
        summaries[name]=dict(current_mean=float(current.mean()),baseline_mean=float(baseline.mean()),
                             paired_gain=float(np.mean(baseline-current)),
                             current_below_five=int(np.sum(current<.05)),baseline_below_five=int(np.sum(baseline<.05)))
    write(root/'reference-error-sensitivity.json',dict(status='passed',cases=64,
        definition='Re-score identical frozen predictions against retained accepted FEM space/time refinement trajectories',
        primary='fine',summaries=summaries,rows=rows))
    print(summaries,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    args=parser.parse_args();evaluate(args.study)
