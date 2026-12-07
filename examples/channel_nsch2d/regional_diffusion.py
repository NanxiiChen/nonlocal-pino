"""Mixed-boundary CH diffusion using the quadratic regional graph energy.

For each visible physical pair, the conductance is V_i V_j K(r). A free
node receives K(r)V_j(f_j-f_i). Wall and outlet have no exterior bonds.
The inflow Dirichlet volume constraint occupies a straight exterior collar
of width delta, with prescribed values phi=1 and mu=0. Its known terms
can be summed into one conductance per target. Inlet nodes are also fixed.
"""
import numpy as np
from numpy.polynomial import Polynomial
from scipy.spatial import cKDTree

from examples.channel_nsch2d.geometry import _piece_basis, random_walls


def validate(c):
    if (set(c.phase_diffusion) != {'kind'} or c.phase_diffusion.kind != 'symmetric_regional_neumann'
            or not random_walls(c) or c.nl.method != 'integral_moment'
            or 'phase_transport' not in c or c.phase_transport.kind != 'integral_conservative'
            or 'velocity' not in c or 'time_derivative' not in c
            or any(key in c for key in ('stagger', 'chemical_constraint', 'stress_formulation',
                                        'residual_transform', 'droplet_metric', 'phase_metric'))
            or ('spatial' in c.sample and c.sample.spatial.mode != 'full')):
        raise ValueError('Regional scalar diffusion needs the full random-wall integral/time-JVP streamfunction recipe')
    if c.nl.delta > c.geometry.start:
        raise ValueError('The entire prescribed inlet collar must see a straight channel')


def _clear_bonds(points, rows, adjacent, amplitudes, c):
    """Check the continuous spline wall on bonds that could leave the fluid."""
    g = c.geometry
    nx, ny = c.sample.Nx+1, c.sample.Ny+1
    wall = points.reshape(nx, ny, 2)[:, [0, -1], 1]
    cols, others = rows//ny, adjacent//ny
    left, right = points[rows, 0], points[adjacent, 0]
    span = right-left
    # Node IDs follow increasing column: every tested pair has left <= right.
    # A wall with |w''|<=K differs from its endpoint chord by <=K*h^2*s*(1-s)/2.
    # If either endpoint clearance is >=K*h^2/2, the whole bond stays inside
    # that wall. Only the remaining pairs require polynomial extrema.
    bound = g.curvature_max*span**2/2
    curved = (span > 0) & (right > g.start) & (left < g.end)
    lower_close = np.maximum(points[rows,1]-wall[cols,0], points[adjacent,1]-wall[others,0]) < bound
    upper_close = np.maximum(wall[cols,1]-points[rows,1], wall[others,1]-points[adjacent,1]) < bound
    coefficients = np.asarray(amplitudes).reshape(2,g.controls)
    pieces = []
    start = g.start
    for width, basis in _piece_basis(g.controls,g.start,g.end,g.taper_width):
        upper, lower = (Polynomial(a @ basis) for a in coefficients)
        pieces.append((start, width, lower, Polynomial([g.height])-upper))
        start += width
    clear = np.ones(len(rows), dtype=bool)
    tol = 256*np.finfo(float).eps*max(g.height, 1.)
    for edge in np.flatnonzero(curved & (lower_close | upper_close)):
        xl, xr = left[edge], right[edge]
        y = points[rows[edge],1]
        slope = (points[adjacent[edge],1]-y)/(xr-xl)
        for x0, width, lower, upper in pieces:
            lo, hi = max(0.,(xl-x0)/width), min(1.,(xr-x0)/width)
            if hi <= lo:
                continue
            chord = Polynomial([y+slope*(x0-xl), slope*width])
            for near, gap in ((lower_close[edge], chord-lower), (upper_close[edge], upper-chord)):
                if not near:
                    continue
                extrema = gap.deriv().roots()
                interior = extrema.real[(np.abs(extrema.imag) < 1e-8) & (extrema.real > lo) & (extrema.real < hi)]
                if np.min(gap(np.r_[lo, interior, hi])) < -tol:
                    clear[edge] = False
                    break
            if not clear[edge]:
                break
    return clear


def _kernel(radius, delta):
    # pi*int_0^delta r^3*K(r)dr=2 gives Delta(x^2)=2 in the bulk.
    return 120/(np.pi*delta**4)*np.maximum(0.,1-radius/delta)**2


def _inlet_collar(points, c):
    """Exterior trapezoidal quadrature with the complementary half inlet row."""
    delta = c.nl.delta
    dx, dy = c.geometry.length/c.sample.Nx, c.geometry.height/c.sample.Ny
    x = -dx*np.arange(int(np.ceil(delta/dx))+1)
    y = dy*np.arange(c.sample.Ny+1)
    xx, yy = np.meshgrid(x,y,indexing='ij')
    ghost = np.column_stack((xx.ravel(),yy.ravel()))
    volume = np.full(xx.shape, dx*dy)
    volume[0] *= .5
    volume[:,[0,-1]] *= .5
    targets = np.flatnonzero(points[:,0] < delta)
    neighbors = cKDTree(points[targets]).sparse_distance_matrix(cKDTree(ghost),delta,output_type='coo_matrix')
    weights = np.zeros(len(points))
    weights[targets] = np.bincount(neighbors.row, weights=_kernel(neighbors.data,delta)*volume.ravel()[neighbors.col],
                                   minlength=len(targets))
    return weights


def regional_stencil(points, volumes, indices, amplitudes, c):
    """Store one nonnegative scalar weight per existing padded neighbor slot."""
    n = len(points)
    delta = c.nl.delta
    rows, slots = np.nonzero(indices > np.arange(n)[:,None])
    adjacent = indices[rows,slots]
    radius = np.linalg.norm(points[rows]-points[adjacent],axis=1)
    clear = _clear_bonds(points,rows,adjacent,amplitudes,c)
    active = clear & (radius < delta)
    i,j,k = rows[active],adjacent[active],_kernel(radius[active],delta)
    # In integral_stencils the true neighbors occupy a prefix. Padded slots
    # contain zero, which is also a valid physical node. Keep its first slot.
    reverse_rows, reverse_slots = np.nonzero(indices < np.arange(n)[:,None])
    reverse_ids = indices[reverse_rows,reverse_slots]
    first_zero = np.argmax(indices == 0,axis=1)
    valid = (reverse_ids != 0) | (reverse_slots == first_zero[reverse_rows])
    reverse_keys = reverse_rows[valid].astype(np.int64)*n+reverse_ids[valid]
    order = np.argsort(reverse_keys)
    targets = j.astype(np.int64)*n+i
    positions = np.searchsorted(reverse_keys[order],targets)
    if np.any(positions == len(order)):
        raise ValueError('Integral neighbor bank has an unmatched physical scalar bond')
    matched = order[positions]
    if not np.array_equal(reverse_keys[matched],targets):
        raise ValueError('Integral neighbor bank does not contain reciprocal scalar bonds')
    weights = np.zeros(indices.shape)
    weights[i,slots[active]] = k*volumes[j]
    weights[j,reverse_slots[valid][matched]] = k*volumes[i]
    counts = np.count_nonzero(weights,axis=1)
    if not np.all(counts):
        raise ValueError('Isolated regional scalar node: refine the grid or enlarge the horizon')
    collar = _inlet_collar(points,c)
    # A vertical clearance > delta*sqrt(1+s_max^2) certifies complete
    # support even on a sloping wall. Report e^T M_2 e / 2 for each axis.
    ny = c.sample.Ny+1
    wall = points.reshape(-1,ny,2)[:,[0,-1],1]
    col = np.arange(n)//ny
    margin = np.minimum(points[:,1]-wall[col,0],wall[col,1]-points[:,1])
    bulk = ((points[:,0] > delta) & (points[:,0] < c.geometry.length-delta)
            & (margin > delta*np.hypot(1.,c.geometry.slope_max)))
    if np.any(bulk):
        displacement = points[indices[bulk]]-points[bulk,None,:]
        half_moment = .5*np.sum(weights[bulk,:,None]*displacement**2,axis=1)
        moments = dict(nodes=int(bulk.sum()),minimum=half_moment.min(axis=0).tolist(),
                       mean=half_moment.mean(axis=0).tolist(),maximum=half_moment.max(axis=0).tolist())
    else:
        moments = dict(nodes=0)
    return dict(scalar_laplacian=weights, inlet_collar=collar), dict(
        kind=c.phase_diffusion.kind,horizon=delta,physical_pairs=len(i),
        wall_occluded_pairs=int(np.sum(~clear)),minimum_neighbors=int(counts.min()),
        maximum_neighbors=int(counts.max()),inlet_collar_nodes=int(np.count_nonzero(collar)),
        scalar_target_rows=int(np.count_nonzero(points[:,0] > 0)),
        measure='mapped trapezoidal volumes',bulk_cartesian_half_second_moment=moments,
        kernel='120/(pi*delta^4)*(1-r/delta)^2',
        wall_outlet='zero exterior conductance',inlet='prescribed nodes and exterior volume collar')
