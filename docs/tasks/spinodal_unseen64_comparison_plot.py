"""Paired unseen64 comparisons of two checkpoints frozen before evaluation."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
import numpy as np

from docs.tasks.spinodal_spatial_jvp_figures import audit_pdf,plt,save,style
from docs.tasks.spinodal_unseen64_fem import read


def plot(root,output,font,pdffonts):
    data=read(root/'comparison.json')
    if data['status']!='passed' or data['count']!=64:
        raise ValueError('Complete paired64-case acceptance required')
    output.mkdir(exist_ok=True);font=font.resolve(strict=True)
    old=np.array([row['phase']['pooled'] for row in data['rows']])
    new=np.array([row['current_error'] for row in data['rows']])
    path=output/'unseen64-fixed-versus-rolling'
    with mpl.rc_context(style(font)):
        figure,axes=plt.subplots(1,2,figsize=(170/25.4,66/25.4))
        for values,color,label in ((old,'#E64B35','Fixed pool, width 256'),(new,'#00A087','Rolling stages, width 384')):
            axes[0].step(np.r_[0.,np.sort(values)],np.arange(65)/64,where='post',color=color,lw=.9,label=label)
        axes[0].axvline(.05,color='#555555',ls=':',lw=.6)
        axes[0].set(xlabel='Phase space-time rel. L² error',ylabel='Empirical cumulative fraction')
        axes[0].xaxis.set_major_locator(MaxNLocator(4))
        axes[0].legend(loc='lower right')
        maximum=max(old.max(),new.max())
        axes[1].plot([0,maximum],[0,maximum],color='#555555',lw=.65,ls='--')
        axes[1].scatter(old,new,s=8,color='#00A087',edgecolors='none')
        axes[1].set(xlabel='Fixed-pool error',ylabel='Rolling-stage error',aspect='equal')
        for ax,label in zip(axes,('(a)','(b)'),strict=True):
            ax.spines[['top','right']].set_visible(False)
            ax.text(.02,.96,label,transform=ax.transAxes,va='top')
        figure.subplots_adjust(left=.10,right=.98,top=.95,bottom=.23,wspace=.33)
        save(figure,path)
    meta=dict(source=str(root/'comparison.json'),count=64,font=str(font),
        metric='Equal-query pooled phase error; all64geometries',
        scope=data['scope'],values=dict(fixed=old.tolist(),rolling=new.tolist()),
        pdf=audit_pdf(path.with_suffix('.pdf'),pdffonts,text_probe='Fixed-pool error'))
    (output/'comparison-figures.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','output','font','pdffonts'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();plot(args.study,args.output,args.font,args.pdffonts)
