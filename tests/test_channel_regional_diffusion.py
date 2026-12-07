"""Mixed scalar graph exchange and full physical residual checks on CPU."""
import unittest

import numpy as np
from ml_collections import ConfigDict
from scipy import sparse

from examples.channel_nsch2d.configs.train_default import get_config
from examples.channel_nsch2d.data import geometry_data
from examples.channel_nsch2d.geometry import nominal_parameters
from examples.channel_nsch2d.online import INTEGER_INPUTS, validate_payload
from examples.channel_nsch2d.problem import validate_config, walls


class RegionalDiffusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = get_config()
        c.phase_diffusion = ConfigDict(dict(kind='symmetric_regional_neumann'))
        cls.c = c
        cls.d, cls.report = geometry_data(nominal_parameters(c),c)
        d = cls.d
        n, k = d['neighbors'].shape
        off = sparse.csr_matrix((d['scalar_laplacian'].ravel(),d['neighbors'].ravel(),
                                 np.arange(0,(n+1)*k,k)),shape=(n,n),copy=True)
        off.sum_duplicates()
        off.eliminate_zeros()
        cls.off = off

    def test_symmetric_energy_constants_and_prescribed_inlet_budget(self):
        d, off = self.d, self.off
        mass, collar = d['volumes'], d['inlet_collar']
        free = d['points'][:,0] > 0
        conductance = sparse.diags(mass) @ off
        antisym = conductance-conductance.T
        self.assertLess(np.max(np.abs(antisym.data),initial=0.), 1e-14)
        self.assertTrue(np.all(off.data > 0))
        self.assertEqual(self.report['phase_diffusion']['scalar_target_rows'],free.sum())
        u = np.random.default_rng(4).normal(size=len(free))
        u[~free] = 1.
        delta = u[d['neighbors']]-u[:,None]
        rate = np.sum(d['scalar_laplacian']*delta,axis=1)+collar*(1-u)
        # Only the free targets evolve. The fixed inlet row and external
        # collar can each exchange mass with those targets.
        boundary_rate = off[free][:,~free] @ u[~free]-off[free][:,~free].sum(axis=1).A1*u[free]
        flux = mass[free] @ (boundary_rate+collar[free]*(1-u[free]))
        self.assertAlmostEqual(mass[free] @ rate[free], flux, places=10)
        dissipation = .5*np.sum(mass[:,None]*d['scalar_laplacian']*delta**2)+mass @ (collar*(1-u)**2)
        self.assertAlmostEqual((mass*(u-1)) @ rate, -dissipation, places=9)
        ones = np.ones(len(free))
        np.testing.assert_array_equal(np.sum(d['scalar_laplacian']*(ones[d['neighbors']]-ones[:,None]),axis=1)
                                      +collar*(1-ones),0.)
        self.assertTrue(np.any(collar[free] > 0))
        self.assertTrue(np.all(collar[d['points'][:,0] >= self.c.nl.delta] == 0))

    def test_curved_wall_visibility_and_bulk_second_moment(self):
        c, d = self.c, self.d
        x = d['points']
        # Independent interior chord samples for all nominal same-wall bonds.
        ny = c.sample.Ny+1
        rows, slots = np.nonzero(d['neighbors'] > np.arange(len(x))[:,None])
        dest = d['neighbors'][rows,slots]
        same_wall = (rows % ny == dest % ny) & np.isin(rows % ny,[0,ny-1])
        i,j,k = rows[same_wall],dest[same_wall],slots[same_wall]
        visible = d['scalar_laplacian'][i,k] > 0
        t = np.linspace(0.,1.,33)[None,:,None]
        path = x[i,None,:]*(1-t)+x[j,None,:]*t
        lower, upper = walls(path[:,:,0],d['amplitudes'],c,xp=np)
        gap = np.minimum(path[:,:,1]-lower,upper-path[:,:,1]).min(axis=1)
        self.assertGreater(np.sum(gap < -1e-8),0)
        self.assertTrue(np.all(~visible[gap < -1e-8]))
        self.assertTrue(np.all(gap[visible] >= -1e-11))
        # For f=(x-x*)^2 or (y-y*)^2 the infinite-domain answer is two.
        bulk = (x[:,0] > .3) & (x[:,0] < .8) & (x[:,1] > .2) & (x[:,1] < .8)
        disp = x[d['neighbors'][bulk]]-x[bulk,None,:]
        moments = np.sum(d['scalar_laplacian'][bulk,:,None]*disp**2,axis=1)
        np.testing.assert_allclose(moments,2.,rtol=.02)

    def test_actual_input_contract_and_loss_names(self):
        from examples.channel_nsch2d.losses import part_names
        validate_config(self.c)
        data = {k:v.astype('int32' if k in INTEGER_INPUTS else self.c.train.compute_dtype)
                for k,v in self.d.items()}
        validate_payload(data,self.c)
        self.assertEqual(part_names(self.c),('phase','chemical','momentum_x','momentum_y','outlet_traction'))
        self.assertEqual(len(part_names(get_config())),9)

    def test_jvp_loss_gradients_include_scalar_wall_rows_and_keep_traction(self):
        import equinox as eqx
        import jax
        import jax.numpy as jnp
        from examples.channel_nsch2d.losses import make_loss_fn, make_time_parts_fn
        from examples.channel_nsch2d.network import build_network
        c = get_config()
        c.phase_diffusion = self.c.phase_diffusion
        c.sample.Nx, c.sample.Ny, c.sample.boundary_points = 24, 12, 6
        c.nl.delta, c.nl.neighbors = .6, 192
        c.arch.width, c.arch.heads, c.arch.condition_depth, c.arch.decoder_depth = 4,1,1,1
        c.arch.spatial_features, c.arch.time_features = 2,4
        d,_ = geometry_data(nominal_parameters(c),c)
        tf = {k:jnp.asarray(v,dtype=jnp.int32 if np.issubdtype(v.dtype,np.integer) else jnp.float32)[None]
              for k,v in d.items()}
        net = build_network(c,jax.random.PRNGKey(42))
        times = jnp.array([.5,1.])
        loss = eqx.filter_jit(eqx.filter_value_and_grad(make_loss_fn(c),has_aux=True))
        (val, parts), grad = loss(net,tf,times)
        self.assertTrue(np.isfinite(val))
        self.assertTrue(all(np.isfinite(v).all() for v in jax.tree.leaves(grad)))
        time_parts = eqx.filter_jit(make_time_parts_fn(c))(net,tf,times)
        np.testing.assert_allclose(parts,time_parts.mean(axis=(0,1)),rtol=2e-5)
        # Perturb only the wall targets' diffusion. Both scalar rows must see
        # the change, while momentum and the original traction stay identical.
        wall = (d['interior']==0) & (d['points'][:,0]>0) & (d['points'][:,0]<c.geometry.length)
        changed = dict(tf,scalar_laplacian=tf['scalar_laplacian'].at[:,wall,:].multiply(2.))
        (_, new_parts),_ = loss(net,changed,times)
        self.assertTrue(np.all(np.asarray(parts[:2]) != np.asarray(new_parts[:2])))
        np.testing.assert_array_equal(parts[2:],new_parts[2:])
