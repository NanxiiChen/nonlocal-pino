"""Unseen64 empirical error distribution, physical-time curves and ranked maps."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.patches import Circle,Ellipse
from matplotlib.ticker import MaxNLocator
import numpy as np

from docs.tasks.spinodal_spatial_jvp_figures import audit_pdf,plt,save,style
from docs.tasks.spinodal_unseen64_fem import arrays,read,MODEL_SHA


def plot(root,output,font,pdffonts):
    result=read(root/'results.json');request=read(root/'cohort-freeze.json')
    if result['checkpoint_sha256']!=MODEL_SHA or len(result['rows'])!=64:
        raise ValueError('Only the frozen complete64-case result can be plotted')
    output.mkdir(exist_ok=False);font=font.resolve(strict=True)
    rows=result['rows'];errors=np.array([row['phase']['pooled'] for row in rows])
    time=np.asarray(request['physical_times']);trajectories=np.array([row['phase']['by_time'] for row in rows])
    with mpl.rc_context(style(font)):
        figure,axes=plt.subplots(1,2,figsize=(170/25.4,66/25.4))
        ax=axes[0]
        ax.step(np.r_[0.,np.sort(errors)],np.arange(65)/64,where='post',color='#00A087',lw=.9)
        ax.axvline(.05,color='#555555',ls=':',lw=.65,label='0.05 threshold')
        ax.set(xlabel='Phase space-time rel. L² error',ylabel='Empirical cumulative fraction')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.legend(loc='lower right')
        ax=axes[1]
        for values in trajectories:
            ax.plot(time,values,color='#8491B4',lw=.45,alpha=.25)
        mean=trajectories.mean(axis=0);sd=trajectories.std(axis=0,ddof=1)
        ax.fill_between(time,mean-sd,mean+sd,color='#00A087',alpha=.18,linewidth=0)
        ax.plot(time,mean,color='#00A087',lw=1.,marker='o',ms=2,label='Mean ± SD')
        ax.set(xlabel='Physical time',ylabel='Phase spatial rel. L² error',xticks=time)
        ax.legend(loc='lower right')
        for ax,label in zip(axes,('(a)','(b)'),strict=True):
            ax.spines[['top','right']].set_visible(False)
            ax.text(.02,.96,label,transform=ax.transAxes,va='top')
        figure.subplots_adjust(left=.10,right=.985,top=.95,bottom=.23,wspace=.33)
        save(figure,output/'unseen64-errors')
    ranked=sorted(rows,key=lambda row:(row['phase']['pooled'],row['index']))
    selected=[ranked[i] for i in (0,31,63)]
    geometry=read(root/'physics-config.json')['geometry']
    mapped=[]
    for row in selected:
        data=arrays(root/row['file'])
        mesh=arrays(root/'fem'/str(row['index'])/'queries.npz')
        np.testing.assert_array_equal(data['points'],mesh['points'])
        mapped.append((row,mesh,data))
    phase_limit=float(np.ceil(max(np.abs(data[key][-1]).max() for _,_,data in mapped for key in ('phi','fem'))*10)/10)
    error_limit=float(np.ceil(max(np.abs(data['phi'][-1]-data['fem'][-1]).max() for _,_,data in mapped)*20)/20)
    cmap=LinearSegmentedColormap.from_list('phase',['#3C5488','#F7F7F7','#E64B35'])
    with mpl.rc_context(style(font)):
        figure,axes=plt.subplots(3,3,figsize=(170/25.4,128/25.4))
        cx,cy=geometry['center'];a,b=geometry['axes']
        for r,((row,mesh,data),rank) in enumerate(zip(mapped,('Best','Middle','Worst'),strict=True)):
            polys=mesh['mesh_points'][mesh['mesh_cells']]
            values=(data['fem'][-1],data['phi'][-1],data['phi'][-1]-data['fem'][-1])
            for col,(ax,value) in enumerate(zip(axes[r],values,strict=True)):
                limit=error_limit if col==2 else phase_limit
                collection=PolyCollection(polys,cmap=cmap,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),edgecolors='face',linewidths=.04)
                collection.set_array(value);ax.add_collection(collection)
                ax.add_patch(Ellipse((cx,cy),2*a,2*b,fill=False,edgecolor='#333333',linewidth=.5))
                for x,y,radius in data['holes']:
                    ax.add_patch(Circle((x,y),radius,fill=False,edgecolor='#333333',linewidth=.5))
                ax.set(xlim=(cx-a-.01,cx+a+.01),ylim=(cy-b-.01,cy+b+.01),aspect='equal')
                ax.set_axis_off()
                if r==0:
                    ax.set_title(('FEM','PINO','PINO − FEM')[col])
                if col==0:
                    ax.text(-.04,.5,f"{rank} / {row['index']}",rotation=90,va='center',ha='center',transform=ax.transAxes,fontsize=6)
        for position,limit,label in (([.12,.105,.45,.018],phase_limit,'Phase'),([.70,.105,.22,.018],error_limit,'Signed error')):
            bar=figure.colorbar(mpl.cm.ScalarMappable(norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),cmap=cmap),
                               cax=figure.add_axes(position),orientation='horizontal',ticks=[-limit,0,limit])
            bar.solids.set_rasterized(False);bar.set_label(label,labelpad=1)
        figure.suptitle(f'Physical time {time[-1]:g}',fontsize=7)
        figure.subplots_adjust(left=.08,right=.99,top=.90,bottom=.17,wspace=.08,hspace=.10)
        save(figure,output/'unseen64-ranked-fields')
    provenance=dict(source=str(root/'results.json'),cohort=str(root/'cohort-freeze.json'),checkpoint_sha256=MODEL_SHA,
        font=str(font),count=64,time=time.tolist(),distribution='Empirical CDF, all64 pooled equal-query errors',
        temporal='All64 raw per-time errors; mean ± across-geometry sample SD, not a confidence band',
        ranked_fields=dict(rule='Ranks0,31,63 of the complete64-case phase-error cohort, ties by drawID',
                           indices=[row['index'] for row in selected],errors=[row['phase']['pooled'] for row in selected],
                           phase_limit=phase_limit,error_limit=error_limit,display='Original cell-centroid values; no interpolation'),
        pdf={path.name:audit_pdf(path,pdffonts,text_probe='Phase' if 'ranked' in path.stem else 'Physical time')
             for path in sorted(output.glob('*.pdf'))})
    (output/'figures.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','output','font','pdffonts'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();plot(args.study,args.output,args.font,args.pdffonts)
