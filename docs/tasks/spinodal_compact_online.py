"""Input-only Cartesian graph builder for the existing rolling controller."""

from ml_collections import ConfigDict
import numpy as np
from scipy import sparse
import time

from docs.tasks.spinodal_cartesian_nonlocal import cartesian_quadrature, lattice_scale
from docs.tasks.spinodal_direct_solve import graph, max_abs
from docs.tasks.spinodal_jvp_bank import extract_neighbors
from examples.confined_ch2d.operator_online import sample_geometry
from examples.confined_ch2d.operator_problem import condition, fixed_initial


def compact_input(config, draw_id):
    start = time.perf_counter()
    c = ConfigDict(config)
    settings = c.operator.compact_graph
    if set(settings) != {"kind", "spacing", "delta", "order"} or settings.kind != "cartesian":
        raise ValueError("Explicit qualified Cartesian quadrature settings are required")
    holes = sample_geometry(c, draw_id)
    points, volumes = cartesian_quadrature(c.geometry.to_dict(), holes, settings.spacing, settings.order)
    mesh_seconds = time.perf_counter()-start
    tick = time.perf_counter()
    A, _, _ = graph(points, volumes, holes, settings.delta, True)
    A = A*lattice_scale(settings.delta, settings.spacing)
    weighted = sparse.diags(volumes)@A
    checks = dict(constants=max_abs(A@np.ones(len(points))),
                  exchange=max_abs((weighted-weighted.T).data),
                  conservation=max_abs(A.T@volumes))
    if max(checks.values()) > 1e-8:
        raise ValueError(f"Compact graph invariants failed for draw {draw_id}: {checks}")
    neighbors, coefficients = extract_neighbors(A)
    initial = fixed_initial(points,c,xp=np)
    features, measure = condition(holes,c)
    n, degree = neighbors.shape
    nmax, kmax = c.operator.online.max_points, c.operator.online.max_neighbors
    if n > nmax or degree > kmax:
        raise ValueError(f"Compact online overflow at draw {draw_id}: {n}/{nmax}, {degree}/{kmax}")
    padded_neighbors = np.broadcast_to(np.arange(nmax,dtype=np.int32)[:,None],(nmax,kmax)).copy()
    padded_neighbors[:n,:degree] = neighbors
    data = dict(points=np.pad(points,((0,nmax-n),(0,0))),volumes=np.pad(volumes,(0,nmax-n)),
                initial=np.pad(initial,(0,nmax-n)),neighbors=padded_neighbors,
                coefficients=np.pad(coefficients,((0,nmax-n),(0,kmax-degree))),
                condition=features,condition_weights=measure)
    if any(not np.isfinite(value).all() for value in data.values()):
        raise ValueError(f"Nonfinite compact input at draw {draw_id}")
    record = dict(draw_id=draw_id,holes=holes.tolist(),nodes=n,degree=degree,area=float(volumes.sum()),
                  seconds=dict(mesh=mesh_seconds,assembly=time.perf_counter()-tick),
                  constant_mode_error=checks["constants"],graph_checks=checks,
                  graph=settings.to_dict(),pde_solves=0,fem_solves=0)
    return data,record
