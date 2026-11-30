"""Summarize and plot the Ceramic positive-time wall measurements."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import style
from docs.tasks.paper_ceramic_wall import DISTANCES, GROUPS, LABELS, METHODS, PILOTS, REGIONS, csv_rows, read, write

PLOT_METHODS=[1,2,3,0]
NAMES=['FEM ref.','Nonlocal','Local AD','FEM PINO']
COLORS=['#3C5488','#E64B35','#4DBBD5','#00A087']
QUANTITIES=['flux_um_s','dphi_per_um']


def pooled(v,w):
    # v: (..., time, position, variable); equal saved positive times.
    return np.sqrt(np.average(np.mean(v**2,axis=-3),axis=-2,weights=w))


def crossings(phi,s,xy,perimeter):
    ext=np.r_[phi,phi[0]]-.5
    hits=np.flatnonzero((ext[:-1]>=0)!=(ext[1:]>=0))
    after=np.r_[s[1:],perimeter]
    frac=ext[hits]/(ext[hits]-ext[hits+1])
    arc=s[hits]+frac*(after[hits]-s[hits])
    pos=xy[hits]+frac[:,None]*(xy[(hits+1)%len(xy)]-xy[hits])
    return list(zip(arc,pos,strict=True))


def collect(root):
    full=root/'full'; pilot=root/'pilot'
    assert read(full/'receipt.json')['ids']==list(range(64))
    # Explicitly retain the same first physical geometry; choose earliest contacting
    # particle in this geometry, ties by ascending original ID.
    all_rows=[];sensitivity=[]; contact=[]; cross=[]; series=[]; controls=[]
    for i in range(64):
        with np.load(full/f'wall_{i:03d}.npz') as f:
            v=f['values'];w=f['weights_um'];g=f['segment_index'];wp=f['wall_phi_all_times'][0]
            t=f['times_s'];arc=f['arc_um'];xy=f['wall_xy_star']*50
            order=f['q_order_alternative_minus_primary_flux_um_s'];wt=f['wall_trace_times_s']
        if i in PILOTS:
            with np.load(pilot/f'fine_{i:03d}.npz') as f:
                fine=f['values'];finewall=f['wall_phi_all_times']
        for segment,ids in zip(REGIONS,GROUPS):
            mask=np.isin(g,ids); length=w[mask]
            x=v[:,:,:,mask,:]
            pooled_all=pooled(x,length)
            dvec=np.stack([pooled(x[:,d]-x[:,1],length) for d in (0,2)],axis=1)
            alt_vec=np.sqrt(np.average(np.mean(order[:,:,mask]**2,axis=1),axis=-1,weights=length))
            alternative_flux=np.sqrt(np.average(np.mean((x[:,1,:,:,0]+order[:,:,mask])**2,axis=1),axis=-1,weights=length))
            for a,key in enumerate(METHODS):
                for di,d in enumerate(DISTANCES):
                    all_rows.append(dict(case=i,method=key,segment=segment,distance_um=d*50,
                        rms_flux_um_s=pooled_all[a,di,0],rms_dphi_per_um=pooled_all[a,di,1]))
                sensitivity.append(dict(case=i,method=key,segment=segment,
                    distance_perturbation_max_pointwise_flux_rms_um_s=np.max(dvec[a,:,0]),
                    distance_perturbation_max_pointwise_dphi_rms_per_um=np.max(dvec[a,:,1]),
                    alternative_q_order_flux_rms_um_s=alternative_flux[a],
                    q_order_difference_pointwise_flux_rms_um_s=alt_vec[a]))
            if i in PILOTS:
                fv=fine[1][:,mask]
                base=x[0,1]
                scalars=pooled(fv,length)
                pointdiff=pooled(fv-base,length)
                controls.append(dict(case=i,segment=segment,base_flux=pooled_all[0,1,0],fine_flux=scalars[0],
                    fine_minus_base_flux_rms=pointdiff[0],base_dphi=pooled_all[0,1,1],fine_dphi=scalars[1],fine_minus_base_dphi_rms=pointdiff[1]))
            if len(ids)!=1 or ids[0]>=6: continue
            pi=ids[0];trace=wp[:,mask];contact_idx=np.flatnonzero(np.min(trace,axis=1)<=.5)
            first=int(contact_idx[0]) if len(contact_idx) else -1
            if first==0:raise ValueError('FEM front reached particle initially')
            record=dict(case=i,particle=pi,contact_detected=bool(first>=1),
                        last_pre_s=float(wt[first-1]) if first>0 else '',first_contact_s=float(wt[first]) if first>0 else '')
            if i in PILOTS:
                fine_idx=np.flatnonzero(np.min(finewall[:,mask],axis=1)<=.5)
                record['fine_first_contact_s']=float(wt[fine_idx[0]]) if len(fine_idx) else ''
            else:record['fine_first_contact_s']=''
            contact.append(record)
            for ti,ts in enumerate(t):
                traces=trace[ti+1];fraction=np.average(traces<=.5,weights=length)
                for loc,p in crossings(traces,arc[mask],xy[mask],length.sum()):
                    cross.append(dict(case=i,particle=pi,time_s=ts,arc_um=loc,x_um=p[0],y_um=p[1]))
                vals=np.sqrt(np.average(x[:,1,ti]**2,axis=1,weights=length))
                for a,name in enumerate(METHODS):
                    series.append(dict(case=i,particle=pi,method=name,time_s=ts,contact_detected=bool(first>=1),
                        relative_index=ti+1-first if first>=1 else '',fraction_wall_phi_le_half=fraction,
                        rms_flux_um_s=vals[a,0],rms_dphi_per_um=vals[a,1]))
    return all_rows,sensitivity,contact,cross,series,controls


def aggregate(rows,group,cols):
    by={}
    for r in rows:
        k=tuple(r[c] for c in group)
        by.setdefault(k,[]).append([r[c] for c in cols])
    out=[]
    for tup,vals in by.items():
        a=np.array(vals);r=dict(zip(group,tup));r['n']=len(a)
        for i,name in enumerate(cols):
            for fn,label in [(np.mean,'mean'),(np.median,'median'),(np.min,'min'),(np.max,'max')]:
                r[f'{label}_{name}']=fn(a[:,i])
        out.append(r)
    return out


def draw(root,rows,contacts,cross):
    ct=min((r for r in contacts if r['case']==0 and r['contact_detected']),key=lambda r:(r['first_contact_s'],r['particle']))
    k=ct['particle']
    with np.load(root/'full/wall_000.npz') as f:
        m=f['segment_index']==k; vv=f['values'][:,1][:,:,m,:]; t=f['times_s']; w=f['weights_um'][m];s=f['arc_um'][m]
        phase=f['wall_phi_all_times'][0,1:][:,m]
    it=np.argmin(abs(t-ct['first_contact_s']))
    assert 0<it<len(t)-1
    with plt.rc_context(style()):
        fig,axes=plt.subplots(3,3,figsize=(170/25.4,113/25.4),
            gridspec_kw={'width_ratios':[1.55,1,1]},layout='constrained')
        ylim=np.max(abs(vv[:,it-1:it+2,:,0]))*1.07
        for row,(st,reg) in enumerate(zip(range(it-1,it+2),['particles','closed_exterior','reservoir'])):
            ax=axes[row,0];P=w.sum()
            arc=np.r_[s,P]
            ax.fill_between(arc,-ylim,ylim,where=np.r_[phase[st]<=.5,phase[st,0]<=.5],
                            color='#E2E2E2',alpha=.75,linewidth=0)
            for h in cross:
                if h['case']==0 and h['particle']==k and h['time_s']==t[st]:
                    ax.axvline(h['arc_um'],ls=':',color='#535353',lw=.7)
            for a in PLOT_METHODS:
                v=vv[a,st,:,0]
                ax.plot(arc,np.r_[v,v[0]],c=COLORS[a],lw=.9,label=NAMES[a])
            ax.axhline(0,color='#777777',lw=.4);ax.set_xlim(0,P);ax.set_ylim(-ylim,ylim)
            ax.set_title(f'{chr(97+3*row)}   Particle {k}, {t[st]:.0f} s',loc='left')
            ax.set_ylabel('Flux (µm/s)')
            if row==2:ax.set_xlabel('Perimeter coordinate (µm)')
            for col,obs in enumerate(QUANTITIES,1):
                ax=axes[row,col]
                selected=[r for r in rows if r['segment']==reg and r['distance_um']==.4]
                arr=np.array([[r['rms_'+obs] for r in selected if r['method']==METHODS[a]] for a in PLOT_METHODS]).T
                if arr.shape!=(64,4) or np.min(arr)<=0: raise ValueError('Bad paired RMS')
                ax.plot(np.arange(4),arr.T,color='#888888',alpha=.23,lw=.3)
                for x,meth in enumerate(PLOT_METHODS):
                    ax.scatter(np.full(len(arr),x),arr[:,x],s=3,c=COLORS[meth],alpha=.37,linewidths=0)
                    ax.plot([x-.18,x+.18],[np.median(arr[:,x])]*2,color='black',lw=1.05)
                ax.set_yscale('log');ax.set_xlim(-.4,3.4);ax.set_xticks(range(4),['NL','AD','F-PINO','FEM'])
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
                ax.minorticks_off()
                ax.set_title(f"{chr(97+row*3+col)}   "+{'particles':'Particle walls','closed_exterior':'Closed exterior','reservoir':'Reservoir mouth'}[reg],loc='left')
                ax.set_ylabel('Flux RMS (µm/s)' if col==1 else 'Phase gradient RMS (1/µm)')
        axes[0,0].legend(ncol=2,loc='upper left',labelspacing=.18,columnspacing=.7,handlelength=1.4)
        fig.savefig(root/'ceramic-wall-flux.pdf');fig.savefig(root/'ceramic-wall-flux.png',dpi=300);plt.close(fig)
    return dict(case=0,particle=int(k),last_pre_s=ct['last_pre_s'],first_contact_s=ct['first_contact_s'],
                panels_s=t[it-1:it+2].tolist(),contact_fraction=np.average(phase[it]<=.5,weights=w),
                first_frame_crossings=[r for r in cross if r['case']==0 and r['particle']==k and r['time_s']==t[it]])


def run(out):
    rows,sens,ct,cross,series,controls=collect(out)
    result=out/'summary';result.mkdir(exist_ok=False)
    csv_rows(result/'geometry_pooled.csv',rows);csv_rows(result/'operator_sensitivity.csv',sens)
    csv_rows(result/'refinement_paired.csv',controls);csv_rows(result/'particle_contact.csv',ct)
    csv_rows(result/'contact_intersections.csv',cross);csv_rows(result/'particle_event_series.csv',series)
    for label,grouped in [('geometry',aggregate(rows,['segment','distance_um','method'],['rms_flux_um_s','rms_dphi_per_um'])),
        ('refinement',aggregate(controls,['segment'],['base_flux','fine_flux','fine_minus_base_flux_rms','base_dphi','fine_dphi','fine_minus_base_dphi_rms'])),
        ('sensitivity',aggregate(sens,['segment','method'],list(sens[0])[3:]))]:
        csv_rows(result/(label+'_summary.csv'),grouped)
    # Paired, equally weighted particles with available pre/first/post frames.
    events=[r for r in ct if r['contact_detected'] and r['first_contact_s']>35+1e-6 and r['first_contact_s']<350-1e-6]
    ids={(r['case'],r['particle']) for r in events}
    aligned=[r for r in series if (r['case'],r['particle']) in ids and r['relative_index'] in (-1,0,1)]
    csv_rows(result/'event_summary.csv',aggregate(aligned,['method','relative_index'],['rms_flux_um_s','rms_dphi_per_um','fraction_wall_phi_le_half']))
    figure=draw(out,rows,ct,cross)
    allref=[r for r in ct if r['case'] in PILOTS]
    disagree=sum(r['first_contact_s']!=r['fine_first_contact_s'] for r in allref)
    write(result/'summary.json',dict(status='passed',primary_distance_um=.4,geometries=64,times=10,methods=4,
        total_particles=len(ct),contacted_particles=sum(r['contact_detected'] for r in ct),complete_event_triples=len(ids),
        pilot_contact_timing=dict(particles=len(allref),changed_first_saved_contact=disagree),figure=figure,
        contact_definition='First saved local FEM wall-vertex phi <= 0.5; last pre and first contact bound the observation. Threshold crossings on each perimeter from periodic linear interpolation. No contact by 350s is right-censored.',
        pairing='Per geometry, RMS over 10 equally weighted positive snapshots and arc quadrature; groups aggregate all six particle arcs or all five closed exterior segments by true length. Aggregate statistics give each geometry equal weight.',
        plot_bounds='Shared signed ordinate for the three profiles. Gray = FEM phase <=0.5, vertical dotted lines indicate threshold crossings; connected points = one geometry; black horizontal marks = cohort medians; all numerical FEM data use same reconstruction.'))
    print('Completed',len(rows),'pooled records;',sum(r['contact_detected'] for r in ct),'particle contacts;',len(ids),'full event triples')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
