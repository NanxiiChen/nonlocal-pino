"""One-sided wall-normal measurements from the archived Ceramic three-method fields."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.tri import Triangulation
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from examples.particle_corrosion2d.geometry import boundary

STUDY = Path('docs/tasks/ceramic-fem-comparison-figures.json')
PILOTS = (0, 21, 42, 63)
DISTANCES = (.006, .008, .010)
METHODS = ('local_FEM', 'nonlocal_replay', 'local_ad', 'fem_weak')
LABELS = [f'particle_{i}' for i in range(6)] + ['top_left', 'reservoir', 'top_right', 'right', 'bottom', 'left']
REGIONS = [*LABELS, 'particles', 'closed_exterior']
GROUPS = [[i] for i in range(12)] + [list(range(6)), [6, 8, 9, 10, 11]]


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def csv_rows(path, rows):
    with Path(path).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def layout(geom, cfg):
    xy, normals, weights, groups, arc = [], [], [], [], []
    theta = np.arange(256)*2*np.pi/256
    for g, particle in enumerate(geom['particles']):
        pts, n, _ = boundary(particle,theta)
        edge = np.linalg.norm(np.roll(pts,-1,axis=0)-pts,axis=1)
        xy.extend(pts); normals.extend(-n); weights.extend((edge+np.roll(edge,1))/2)
        arc.extend(np.r_[0, np.cumsum(edge[:-1])]); groups.extend([g]*len(theta))
    geomcfg=cfg['geometry']
    x0,x1=geomcfg['pit_x']-geomcfg['mouth_half_width'],geomcfg['pit_x']+geomcfg['mouth_half_width']
    lx,ly=geomcfg['length'],geomcfg['height']
    verts=np.array([[0,0],[x0,0],[x1,0],[lx,0],[lx,ly],[0,ly],[0,0]])
    for k,(a,b) in enumerate(zip(verts[:-1],verts[1:])):
        delta=b-a; length=np.linalg.norm(delta)
        count=int(np.ceil(length/.005))
        s=(np.arange(count)+.5)*length/count
        xy.extend(a+s[:,None]*delta/length)
        normals.extend(np.tile([delta[1]/length,-delta[0]/length],(count,1)))
        weights.extend(np.full(count,length/count));arc.extend(s);groups.extend([6+k]*count)
    return tuple(np.array(a) for a in (xy,normals,weights,groups,arc))


def wall_matrix(pts,xy,wall_id):
    # At every smooth particle wall query the polygon vertex is exactly a FEM DOF.
    # On outer straight edges use the exact P1 trace at fixed midpoint queries.
    tree=cKDTree(pts);rows=[];cols=[];weights=[]
    holes=wall_id<6
    d,idx=tree.query(xy[holes])
    if d.max()>1e-10:
        raise ValueError(f'Missing common particle vertex: {d.max()}')
    rows.extend(np.flatnonzero(holes));cols.extend(idx);weights.extend(np.ones(len(idx)))
    for g in range(6,12):
        idx=np.flatnonzero(wall_id==g);fixed=0 if g in (9,11) else 1; varying=1-fixed
        nodes=np.flatnonzero(np.abs(pts[:,fixed]-xy[idx[0],fixed])<1e-12)
        nodes=nodes[np.argsort(pts[nodes,varying])]
        coords=pts[nodes,varying]
        right=np.searchsorted(coords,xy[idx,varying])
        if np.any((right==0)|(right==len(nodes))):raise ValueError('Unbracketed exterior point')
        alpha=(xy[idx,varying]-coords[right-1])/(coords[right]-coords[right-1])
        rows.extend(np.tile(idx,2));cols.extend(np.r_[nodes[right-1],nodes[right]])
        weights.extend(np.r_[1-alpha,alpha])
    return csr_matrix((weights,(rows,cols)),shape=(len(xy),len(pts)))


def inside_matrix(pts,tri,find,query):
    ids=find(query[:,0],query[:,1])
    if np.any(ids<0):raise ValueError(f'{(ids<0).sum()} inward queries outside the conforming FEM mesh')
    node=tri[ids];v=pts[node]
    uv=np.linalg.solve(np.stack((v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=-1), (query-v[:,0])[...,None])[...,0]
    bary=np.column_stack((1-uv.sum(axis=1),uv))
    if np.min(bary)<-1e-9:raise ValueError('Invalid barycentric coordinates')
    return csr_matrix((bary.ravel(),(np.repeat(np.arange(len(ids)),3),node.ravel())),shape=(len(query),len(pts)))


def operators(mesh,layout):
    pts=mesh['points'];tri=mesh['triangles'];xy,n,_,g,_=layout
    trace=wall_matrix(pts,xy,g)
    find=Triangulation(pts[:,0],pts[:,1],tri).get_trifinder()
    sample={}
    for d in DISTANCES:
        mats=[inside_matrix(pts,tri,find,xy-j*d*n) for j in (1,2)]
        sample[d]=(trace,*mats)
    return sample


def derivative(values, matrices, d):
    # values: (time,node); positive n points OUT of the reactive medium.
    wall, v1, v2=(m@values.T for m in matrices)
    return (3*wall-4*v1+v2).T/(2*d)


def rms(v,w):
    return np.sqrt(np.sum(v*v*w,axis=-1)/np.sum(w))


def gradients(mesh, sample, fields, cfg, layout, analytic=False):
    ph=cfg['physical'];lc=cfg['nondim']['L_c'];D=ph['D']
    phi,c=np.moveaxis(fields.astype('float64'),-1,0)
    dc=ph['c_se']-ph['c_le']
    q=c-dc*phi**2*(3-2*phi)-ph['c_le']
    vals=[];order_change=[]
    for d,mats in sample.items():
        rate=derivative(q,mats,d)*(-1e6*D/lc) # normalized concentration flux in micrometres/s
        grad=derivative(phi,mats,d)/(1e6*lc) # phase derivative per micrometre
        vals.append(np.stack([rate,grad],axis=-1))
        # Noncommutation control: compute q after instead of before P1 interpolation.
        if d==DISTANCES[1]:
            qp=[]
            for mat in mats:
                p=mat@phi.T;cp=mat@c.T
                qp.append(cp-dc*p*p*(3-2*p)-ph['c_le'])
            alt=(3*qp[0]-4*qp[1]+qp[2]).T/(2*d)*(-1e6*D/lc)
            order_change=alt-rate
    wall=(sample[DISTANCES[1]][0]@phi.T).T
    return np.stack(vals), wall, order_change


def calibration(pts, layout, sample):
    xy,n,w,g,_=layout
    results=[]
    for name,a,b in [('affine',np.array([.7,-.9]),0.),('cosine',np.array([4.,2.4]),.2)]:
        if name=='affine':
            v=pts@a; true=n@a
        else:
            v=np.cos(pts@a+b);true=-np.sin(xy@a+b)*(n@a)
        for d,mat in sample.items():
            err=derivative(v[None,:],mat,d)[0]-true
            if name=='affine' and abs(err).max()>1e-9:raise ValueError('Incorrect orientation, units, or interpolation')
            for label,group in zip(REGIONS,GROUPS):
                m=np.isin(g,group)
                results.append(dict(field=name,d=d,segment=label,absolute_gradient_rms=float(rms(err[m],w[m])),
                                    exact_gradient_rms=float(rms(true[m],w[m])),max_abs=float(np.max(np.abs(err[m])))))
    return results


def wall_rows(index,vals,layout,times,methods):
    # vals shape method x distance x positive time x wall x observable
    _,_,w,g,_=layout; rows=[]
    for method, gradients_ in zip(methods,vals,strict=True):
        for d, v in zip(DISTANCES,gradients_,strict=True):
            for seg,group in zip(REGIONS,GROUPS):
                m=np.isin(g,group)
                Jn=rms(v[:,:,0][:,m],w[m]); grad=rms(v[:,:,1][:,m],w[m])
                for k,t in enumerate(times):
                    rows.append(dict(case=index,method=method,segment=seg,time_s=float(t),
                        distance_um=d*50,rms_flux_um_s=Jn[k],rms_dphi_per_um=grad[k],quadrature_points=int(m.sum()),arc_length_um=w[m].sum()*50))
    return rows


def evaluate(index, study, out, pilot):
    origin=read(STUDY)
    ref_dir=Path(origin['reference']['manifest']).parent
    mf=read(ref_dir/'manifest.json');cfg=mf['config'];rec=mf['cases'][index]
    if cfg['nondim']['L_c']!=5e-5 or cfg['physical']['D']!=8.5e-10 or mf['actual_boundary_points']!=256:raise ValueError('Unexpected physical benchmark')
    case=ref_dir/rec['file']; files=[case]
    with np.load(case) as f:base={k:f[k] for k in ('fields','points','triangles','times','physical_time')}
    layout_=layout(rec['geometry'],cfg);xy,n,w,g,arc=layout_
    mats=operators(base,layout_); obs=[]; traces=[]; orden=[]
    def append(fields):
        v,tr,o=gradients(base,mats,fields,cfg,layout_);obs.append(v[:,1:]);traces.append(tr);orden.append(o[1:])
    append(base['fields'])
    replay=[]
    for arm in origin['arms']:
        ef=Path(arm['evaluation']);summary=read(ef)
        if Path(summary['run'])!=Path(arm['checkpoint']).parent or summary['steps']!=20000 or Path(summary['reference'])!=ref_dir or summary['checkpoint']!='model_final.eqx' or summary['count']!=64:raise ValueError('Wrong recorded endpoint')
        p=ef.parent/f'prediction_{index:03d}.npz';files.append(p)
        with np.load(p) as f:
            for key in ['points','times']:np.testing.assert_array_equal(f[key],base[key])
            pred=f['prediction'].astype(float)
        err=np.sqrt(np.sum((pred-base['fields'])**2,axis=(0,1))/np.sum(base['fields']**2,axis=(0,1)))
        target=summary['records'][index]
        np.testing.assert_allclose(err,[target['phi'],target['concentration']],rtol=5e-6)
        replay.append(dict(method=arm['key'],phi=float(err[0]),c=float(err[1])))
        append(pred)
    vals=np.stack(obs);wall=np.stack(traces)
    times=base['physical_time'][1:]
    if vals.shape!=(4,3,10,len(w),2) or not np.isfinite(vals).all():raise ValueError('Incomplete wall field')
    np.savez_compressed(out/f'wall_{index:03d}.npz',wall_xy_star=xy,outward_normals=n,
        weights_um=50*w,arc_um=50*arc,segment_index=g,distances_um=50*np.array(DISTANCES),
        times_s=times,method_names=np.array(METHODS),wall_phi_all_times=wall,wall_trace_times_s=base['physical_time'],
        observables=np.array(['flux_um_per_s','dphi_per_um']),values=vals,
        q_order_alternative_minus_primary_flux_um_s=np.stack(orden))
    if pilot:
        fine_path=ref_dir/'refinement'/f'space_{index:03d}.npz';files.append(fine_path)
        with np.load(fine_path) as f:fine={k:f[k] for k in ('fields','points','triangles','times','physical_time')}
        np.testing.assert_array_equal(fine['times'],base['times'])
        fm=operators(fine,layout_); fv,fw,_=gradients(fine,fm,fine['fields'],cfg,layout_)
        np.savez_compressed(out/f'fine_{index:03d}.npz',values=fv[:,1:],wall_phi_all_times=fw)
        rows=[]
        for typ,mesh,matrices in [('base',base,mats),('fine',fine,fm)]:
            rows.extend([dict(case=index,mesh=typ,**r) for r in calibration(mesh['points'],layout_,matrices)])
        csv_rows(out/f'manufactured_{index:03d}.csv',rows)
        rows=wall_rows(index,[fv[:,1:],fv[:,1:]-vals[0]],layout_,times,['fine_local_FEM','fine_minus_base_local_FEM'])
        csv_rows(out/f'refinement_{index:03d}.csv',rows)
    csv_rows(out/f'measure_{index:03d}.csv',wall_rows(index,vals,layout_,times,METHODS))
    return dict(case=index,inputs=[dict(path=str(p),sha256=sha(p)) for p in files],native_error_replay=replay)


def run(mode,out):
    source=read(STUDY);ref=Path(source['reference']['manifest'])
    folder=out/mode;folder.mkdir(parents=True,exist_ok=False)
    if mode=='full':
        pilot=read(out/'pilot/receipt.json');assert pilot['status']=='passed' and pilot['ids']==list(PILOTS)
    ids=PILOTS if mode=='pilot' else range(64)
    rows=[evaluate(i,source,folder,mode=='pilot') for i in ids]
    prov=dict(status='passed',ids=list(ids),archived_final_fields=True,
              source_study=str(STUDY),source_study_sha256=sha(STUDY),reference_manifest=str(ref),reference_manifest_sha256=sha(ref),
              arms=[dict(key=a['key'],checkpoint=a['checkpoint'],checkpoint_sha256=sha(a['checkpoint']),
                         config=a['configuration'],config_sha256=sha(a['configuration']),evaluation=a['evaluation']) for a in source['arms']],
              observables=['Jn = -D partial_n q, micrometres/second for normalized concentration','partial_n phi, inverse micrometres'],
              methods=list(METHODS),segments=LABELS,distances_um=[.3,.4,.5],primary_distance_um=.4,
              geometry='256 true shared polygon vertices per analytic particle. Centered two-adjacent-chord arclength weights and negative analytic particle outward normals. Exterior uses 0.005 maximum nondimensional step midpoint segments.',
              stencil='Conforming P1 samples at x, x-d*n and x-2d*n. Outward derivative (3F0-4F1+F2)/(2d). Evaluate q from nodal phi/c before interpolation as in the lumped KKS operator. Alternate order at central d is saved separately.',
              inputs=rows)
    write(folder/'receipt.json',prov)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pilot','full']);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();run(args.mode,args.out)
