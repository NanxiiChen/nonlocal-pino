"""Synchronous geometry-parallel channel training with one global SOAP update."""
from functools import partial

import equinox as eqx
import jax
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from examples.channel_nsch2d.time_batching import make_accumulated_fn


class GeometryParallel:
    """Replicate the rolling input bank; move only sampled slot IDs each step."""

    def __init__(self, c, model, optimizer, loss):
        setting = c.train.parallel
        devices = jax.local_devices()
        if (set(setting) != {'kind', 'devices'} or setting.kind != 'geometry'
                or type(setting.devices) is not int or setting.devices < 2
                or len(devices) != setting.devices or jax.process_count() != 1
                or c.operator.condition_batch % setting.devices):
            raise ValueError('Geometry parallelism requires one process, exactly the configured visible devices, and equal local batches')
        if (any(key in c for key in ('balance', 'stagger', 'causal'))
                or 'spatial' in c.sample or 'ad_sampling' in c.sample
                or 'microbatch' not in c.train):
            raise ValueError('Geometry parallelism supports full-grid, uniform time-microbatched training')
        mesh = Mesh(np.asarray(devices), ('geometry',))
        self.replicated = NamedSharding(mesh, P())
        self.partitioned = NamedSharding(mesh, P('geometry'))
        self.devices = devices
        _, static = eqx.partition(model, eqx.is_array)
        if c.train.microbatch.size == c.sample.Nt:
            value_grad = eqx.filter_value_and_grad(loss, has_aux=True)
        else:
            value_grad = make_accumulated_fn(c, loss)

        @partial(jax.shard_map, mesh=mesh, in_specs=(P(), P('geometry')),
                 out_specs=P('geometry'))
        def take(bank, ids):
            return jax.tree.map(lambda values: values[ids], bank)

        @partial(jax.shard_map, mesh=mesh, in_specs=(P(), P('geometry'), P()),
                 out_specs=P(), check_vma=False)
        def gradient(params, batch, times):
            model = eqx.combine(params, static)
            local = value_grad(model, batch, times)
            # Pack the loss, parts and parameter gradients into one collective.
            vector, unpack = ravel_pytree(local)
            return unpack(jax.lax.pmean(vector, 'geometry'))

        def update(params, state, batch, times):
            (total, parts), grad = gradient(params, batch, times)
            updates, state = optimizer.update(grad, state, params)
            return eqx.apply_updates(params, updates), state, total, parts

        self.take = jax.jit(take, in_shardings=(self.replicated, self.partitioned),
                            out_shardings=self.partitioned)
        self.gradient = jax.jit(gradient, in_shardings=(self.replicated, self.partitioned,
                                self.replicated), out_shardings=self.replicated)
        self.update = jax.jit(update, in_shardings=(self.replicated, self.replicated,
            self.partitioned, self.replicated), out_shardings=self.replicated,
            donate_argnums=(0, 1))
        self.static = static

    def step(self, model, state, batch, times):
        params = eqx.filter(model, eqx.is_array)
        params, state, total, parts = self.update(params, state, batch, times)
        return eqx.combine(params, self.static), state, total, parts

    def memory(self):
        return [dict(id=device.id, kind=device.device_kind, allocator=device.memory_stats())
                for device in self.devices]
