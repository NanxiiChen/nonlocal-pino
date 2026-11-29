"""Cut-cell Cartesian quadrature for the symmetric regional quadratic graph."""

import argparse
import json
from pathlib import Path
import time

from ml_collections import ConfigDict
import numpy as np
from numpy.polynomial.legendre import leggauss

from docs.tasks.spinodal_direct_analysis import clearances, project, reconstruction, regions, relative
from docs.tasks.spinodal_direct_solve import graph, read_fields, read_json
from docs.tasks.spinodal_reduced_nonlocal import basis, integrate, spectral_decomposition
from examples.confined_ch2d.problem import initial_field


def cartesian_quadrature(geometry, holes, spacing, angular_order):
    """Integrate vertical cell sections between analytic CAD crossings."""
    if spacing <= 0 or angular_order < 8:
        raise ValueError("Positive spacing and resolved quadrature order required")
    center = np.asarray(geometry["center"])
    axes = np.asarray(geometry["axes"])
    edges = [lo+spacing*np.arange(int(np.ceil((hi-lo)/spacing))+1)
             for lo, hi in zip(center-axes, center+axes, strict=True)]
    x, y = (array.ravel() for array in np.meshgrid(edges[0][:-1], edges[1][:-1], indexing="ij"))
    lower = np.column_stack((x,y))
    upper = lower+spacing
    distance = np.maximum(np.maximum(lower-center,center-upper),0)
    far = np.maximum(np.abs(lower-center),np.abs(upper-center))
    may_be_fluid = np.sum((distance/axes)**2,axis=1) < 1
    full_fluid = np.sum((far/axes)**2,axis=1) <= 1
    for disk in holes:
        disk_center, radius = disk[:2], disk[2]
        nearest = np.maximum(np.maximum(lower-disk_center,disk_center-upper),0)
        farthest = np.maximum(np.abs(lower-disk_center),np.abs(upper-disk_center))
        may_be_fluid &= np.sum(farthest**2,axis=1) > radius**2
        full_fluid &= np.sum(nearest**2,axis=1) >= radius**2
    full_fluid &= may_be_fluid
    cut = np.flatnonzero(may_be_fluid & ~full_fluid)
    nodes, weights = leggauss(angular_order)
    points = [lower[full_fluid]+spacing/2]
    volume = [np.full(full_fluid.sum(), spacing**2)]
    oval = np.vstack([np.r_[center,axes],np.column_stack((holes[:,:2],holes[:,2],holes[:,2]))])
    def clipped_cell(xlo, ylo, xhi, yhi):
        cx,cy,ax,ay = oval.T
        t = np.maximum(0., 1.-((np.array([ylo,yhi])[:,None]-cy)/ay)**2)
        horizontal = ax*np.sqrt(t)
        breaks = np.r_[xlo,xhi,cx-ax,cx+ax,(cx-horizontal).ravel(),(cx+horizontal).ravel()]
        breaks = np.unique(np.clip(breaks, xlo, xhi))
        half = np.diff(breaks)/2
        qx = ((breaks[:-1]+breaks[1:])/2)[:,None] + half[:,None]*nodes
        vertical = ay*np.sqrt(np.maximum(0., 1.-((qx[...,None]-cx)/ax)**2))
        bot = np.maximum(cy-vertical,ylo)
        top = np.minimum(cy+vertical,yhi)
        bottom = bot[...,0]
        ceiling = np.maximum(top[...,0],bottom)
        length = ceiling-bottom
        y_moment = (ceiling**2-bottom**2)/2
        for disk in range(1,len(oval)):
            lo = np.maximum(bot[...,disk],bottom)
            hi = np.maximum(lo,np.minimum(top[...,disk],ceiling))
            length -= hi-lo
            y_moment -= (hi**2-lo**2)/2
        if np.min(length, initial=0) < -1e-12:
            raise ValueError("Overlapping or inconsistent CAD wall sections")
        w = half[:,None]*weights
        area = np.sum(w*length)
        if area <= 1e-14 * spacing**2:
            return None
        centroid = np.array([np.sum(w*qx*length),np.sum(w*y_moment)])/area
        return area, centroid

    def collect_cell(xlo, ylo, xhi, yhi, depth):
        result = clipped_cell(xlo,ylo,xhi,yhi)
        if result is None:
            return
        area, centroid = result
        outer = np.sum(((centroid-center)/axes)**2) <= 1+1e-12
        holes_clear = np.all(np.linalg.norm(centroid-holes[:,:2],axis=1) >= holes[:,2]-1e-12)
        if outer and holes_clear:
            points.append(centroid[None])
            volume.append(np.array([area]))
            return
        if depth >= 8:
            raise ValueError("Cut-cell subdivision did not yield admissible centroids")
        xm,ym = (xlo+xhi)/2,(ylo+yhi)/2
        for a,b in ((xlo,xm),(xm,xhi)):
            for c,d in ((ylo,ym),(ym,yhi)):
                collect_cell(a,c,b,d,depth+1)

    for index in cut:
        xlo,ylo = lower[index]
        xhi,yhi = upper[index]
        collect_cell(xlo,ylo,xhi,yhi,0)
    points, volume = np.concatenate(points), np.concatenate(volume)
    np.testing.assert_allclose(volume.sum(), np.pi*(np.prod(axes)-sum(holes[:,2]**2)),
                               atol=1e-8, rtol=0)
    clearances(points, holes, geometry)
    return points, volume


def lattice_scale(delta, spacing):
    """Normalize the full-stencil tensor moment to 2I (positive -Laplace sign)."""
    if not delta > spacing:
        raise ValueError("Full lattice requires at least one neighbor in each direction")
    radius = int(np.ceil(delta/spacing))
    integer = np.arange(-radius,radius+1)
    x, y = np.meshgrid(spacing*integer,spacing*integer)
    r = np.hypot(x,y)
    kernel = 120/(np.pi*delta**4)*np.maximum(0,1-r/delta)**2
    measure = kernel*spacing**2
    xx = np.sum(measure*x*x)
    yy = np.sum(measure*y*y)
    np.testing.assert_allclose([xx-yy,np.sum(measure*x*y)],0,atol=1e-12,rtol=0)
    return float(2/xx)


def run(args):
    ref = read_fields(args.fem / f"condition_{args.index}.npz",
                      ("points","volumes","holes","time","phi"))
    spec = read_json(args.fem / "manifest.json")["specification"]
    args.output.mkdir(parents=True, exist_ok=False)
    points, volumes = cartesian_quadrature(spec["geometry"],ref["holes"],args.spacing,args.order)
    remap = reconstruction(points, ref["points"], ref["holes"])
    masks = regions(*clearances(ref["points"],ref["holes"],spec["geometry"]))
    phi0 = initial_field(points, ConfigDict(spec), xp=np)
    rows = []
    for delta in args.horizons:
        start = time.perf_counter()
        A, pairs, visible = graph(points, volumes, ref["holes"],delta,True)
        scale = lattice_scale(delta,args.spacing)
        S, modes = spectral_decomposition(A*scale,volumes,args.modes)
        U, lam, average, y0 = basis(volumes,S,modes,phi0)
        result = integrate(U,lam,average,y0,volumes,ref["time"],spec["physical"],.02,1e-8)
        estimate = project(result["phi"],remap)
        area = {name:relative(estimate[:,mask],ref["phi"][:,mask],ref["volumes"][mask])["pooled"]
                for name,mask in masks.items()}
        equal = relative(estimate,ref["phi"],np.ones(len(ref["points"])))["pooled"]
        row = dict(delta=delta,spacing=args.spacing,index=args.index,scale=scale,nodes=len(points),
                   pairs=int(visible.sum()),modes=args.modes,equal_node=equal,areas=area,
                   elapsed_seconds=time.perf_counter()-start)
        rows.append(row)
        print(json.dumps(row),flush=True)
        np.savez_compressed(args.output/f"delta-{delta:g}.npz", points=points,volumes=volumes,
                            holes=ref["holes"],time=ref["time"],phi=result["phi"],mass=result["mass"],
                            energy=result["energy"])
    (args.output/"audit.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--modes", type=int, required=True)
    parser.add_argument("--horizons", nargs="+", type=float, required=True)
    run(parser.parse_args())
