"""Unseen64 empirical error distribution, physical-time curves and ranked maps."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np

from docs.tasks.spinodal_spatial_jvp_figures import audit_pdf,plt,save,style
from docs.tasks.spinodal_unseen64_fem import arrays,read,MODEL_SHA
from scripts.render_spinodal_coverage import display_mesh, draw_phase, field_scale, save as save_fields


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
        ref=arrays(root/'fem'/str(row['index'])/'reference.npz')
        np.testing.assert_array_equal(data['fem'],ref['phi'])
        np.testing.assert_array_equal(data['time'],time)
        np.testing.assert_array_equal(ref['time'],time)
        mapped.append((display_mesh(data,mesh),data))
    phase_limit=1.0
    error_limit=float(np.ceil(max(np.abs(data['phi'][-1]-data['fem'][-1]).max() for _,data in mapped)*20)/20)
    cmap=LinearSegmentedColormap.from_list('phase',['#3C5488','#F7F7F7','#E64B35'])
    with mpl.rc_context(style(font)):
        width, height = 170, 118
        figure = plt.figure(figsize=(width / 25.4, height / 25.4))
        phase = Normalize(-phase_limit, phase_limit)
        error = Normalize(-error_limit, error_limit)
        for r, ((mesh, data), rank) in enumerate(zip(mapped, ('Best', 'Middle', 'Worst'), strict=True)):
            fem, pino = data['fem'][-1], data['phi'][-1]
            columns = (
                (6.5, 'FEM', fem, phase, None),
                (52.5, 'PINO', pino, phase, mesh['vertex_fem'][-1]),
                (110, 'PINO − FEM', pino - fem, error, None),
            )
            for left, heading, values, norm, reference in columns:
                if not np.all((values >= norm.vmin) & (values <= norm.vmax)):
                    raise ValueError(f'{rank} {heading} exceeds the fixed display range')
                bottom = 2.5 + (2 - r) * 37.2
                ax = figure.add_axes([left / width, bottom / height, 43.5 / width, 35 / height])
                draw_phase(ax, mesh, values, geometry, norm, cmap, reference=reference)
                if r == 0:
                    ax.set_title(heading, pad=3)
                if heading == 'FEM':
                    ax.text(-.07, .5, rank, rotation=90, va='center', ha='center', transform=ax.transAxes)
        for left, norm, label in ((99, phase, 'φ'), (157, error, 'Δφ')):
            bar = field_scale(figure, norm, cmap, width_mm=width, height_mm=height,
                              left_mm=left, bar_height=83, label=label)
            bar.solids.set_rasterized(False)
        save_fields(figure, output, 'unseen64-ranked-fields')
    provenance=dict(source=str(root/'results.json'),cohort=str(root/'cohort-freeze.json'),checkpoint_sha256=MODEL_SHA,
        font=str(font),count=64,time=time.tolist(),distribution='Empirical CDF, all64 pooled equal-query errors',
        temporal='All64 raw per-time errors; mean ± across-geometry sample SD, not a confidence band',
        ranked_fields=dict(rule='Ranks0,31,63 of the complete64-case phase-error cohort, ties by drawID',
                           indices=[row['index'] for row in selected],errors=[row['phase']['pooled'] for row in selected],
                           phase_limit=phase_limit,error_limit=error_limit,display='Original cell-centroid fields and signed errors',
                           contour='FEM zero level on PINO panels using area-weighted vertices on the query mesh'),
        pdf={path.name:audit_pdf(path,pdffonts,text_probe='PINO' if 'ranked' in path.stem else 'Physical time')
             for path in sorted(output.glob('*.pdf'))})
    (output/'figures.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','output','font','pdffonts'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();plot(args.study,args.output,args.font,args.pdffonts)
