"""Measure real sharded channel updates; compare full and sharded gradients."""
import argparse
import json
from pathlib import Path
import time

import equinox as eqx
import jax
import numpy as np

from examples.channel_nsch2d.configs.train_operator_natural_neumann_dual import get_config
from examples.channel_nsch2d.data import geometry_data
from examples.channel_nsch2d.geometry import initial_parameters
from examples.channel_nsch2d.losses import make_loss_fn, part_names
from examples.channel_nsch2d.network import build_network
from examples.channel_nsch2d.parallel import GeometryParallel
from examples.channel_nsch2d.problem import validate_config
from examples.channel_nsch2d.temporal import sample_continuous
from examples.channel_nsch2d.time_batching import make_accumulated_fn
from nonlocal_pinn.training.optimizers import make_optimizer
from nonlocal_pinn.training.runtime import configure_gpu_policy, with_run_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--chunk', required=True, type=int)
    parser.add_argument('--updates', type=int, default=7)
    parser.add_argument('--check-gradient', action='store_true',
                        help='Use two sampled times and compare against single-device full-batch gradients')
    parser.add_argument('--small-grid', action='store_true',
                        help='Run the real gradient check on a coarse channel and a narrower network')
    parser.add_argument('--legacy-bank', type=Path,
                        help='Hardware-only check using saved original scalar-penalty inputs and losses')
    parser.add_argument('--natural-bank', type=Path,
                        help='Precomputed initial natural-Neumann bank for this exact configuration')
    args = parser.parse_args()
    c = with_run_seed(get_config(), 42)
    c.train.microbatch.size = args.chunk
    if args.check_gradient:
        c.sample.Nt = 2
    if args.small_grid:
        if not args.check_gradient or args.legacy_bank or args.natural_bank:
            raise ValueError('The reduced equivalence check must construct its own operators')
        c.sample.Nx, c.sample.Ny, c.nl.delta = 48, 20, .3
        c.arch.width, c.arch.spatial_features = 16, 8
        c.operator.train_conditions = c.operator.condition_batch
    if args.legacy_bank and args.natural_bank:
        raise ValueError('Choose one operator input bank')
    if args.legacy_bank:
        del c.phase_diffusion
    if args.updates < 2:
        raise ValueError('At least two updates are required for a warm timing')
    validate_config(c)
    configure_gpu_policy(c.train.gpu_policy)
    jax.config.update('jax_default_matmul_precision', c.train.matmul_precision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    model_key, data_key = jax.random.split(jax.random.PRNGKey(c.train.seed))
    net = build_network(c, model_key)
    loss = make_loss_fn(c)
    optimizer = make_optimizer(c)
    parallel = GeometryParallel(c, net, optimizer, loss)
    batches = []
    for step in range(args.updates):
        kg, kt = jax.random.split(jax.random.fold_in(data_key, step))
        ids = jax.random.randint(kg, (c.operator.condition_batch,), 0, c.operator.train_conditions)
        batches.append((np.asarray(ids), sample_continuous(kt, c)))
    if args.legacy_bank or args.natural_bank:
        with np.load(args.legacy_bank or args.natural_bank, allow_pickle=False) as archive:
            bank = dict(archive)
        np.testing.assert_array_equal(bank['amplitudes'], initial_parameters(c))
    else:
        # Use every initial geometry actually selected by these updates. The
        # production run additionally keeps unsampled slots ready for the FIFO.
        parameters = initial_parameters(c)
        used = np.unique(np.concatenate([ids for ids, _ in batches]))
        rows = [geometry_data(parameters[index], c)[0] for index in used]
        bank = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        batches = [(np.searchsorted(used, ids).astype(np.int32), ts) for ids, ts in batches]
    dtype = np.dtype(c.train.compute_dtype)
    bank = {k: v.astype(v.dtype if np.issubdtype(v.dtype, np.integer) else dtype, copy=False)
            for k, v in bank.items()}
    if args.natural_bank:
        from examples.channel_nsch2d.online import validate_payload
        for i in range(c.operator.train_conditions):
            validate_payload({key: value[i] for key, value in bank.items()}, c)
    bank = jax.device_put(bank, parallel.replicated)
    params = jax.device_put(eqx.filter(net, eqx.is_array), parallel.replicated)
    state = jax.device_put(optimizer.init(eqx.filter(net, eqx.is_array)), parallel.replicated)
    model = eqx.combine(params, parallel.static)
    report = dict(global_batch=c.operator.condition_batch, time_samples=c.sample.Nt,
                  time_chunk=args.chunk, grid=[c.sample.Nx+1, c.sample.Ny+1],
                  width=c.arch.width, parts=list(part_names(c)), steps=[])
    for step, (ids, times) in enumerate(batches):
        batch = parallel.take(bank, jax.device_put(ids, parallel.partitioned))
        times = jax.device_put(times, parallel.replicated)
        jax.block_until_ready(batch)
        if args.check_gradient and step == 0:
            from jax.flatten_util import ravel_pytree
            serial = eqx.filter_jit(make_accumulated_fn(c, loss))
            device = parallel.devices[0]
            single = serial(net, jax.device_put(batch, device), jax.device_put(times, device))
            split = parallel.gradient(params, batch, times)
            left = np.asarray(ravel_pytree(single[1])[0], dtype=np.float64)
            right = np.asarray(ravel_pytree(jax.device_get(split)[1])[0], dtype=np.float64)
            error = float(np.linalg.norm(left-right)/np.linalg.norm(left))
            np.testing.assert_allclose(np.asarray(single[0][1]), np.asarray(split[0][1]), rtol=5e-5, atol=1e-7)
            if not np.isfinite(error) or error > 1e-4:
                raise ValueError(f'Single-device and sharded gradient relative L2 = {error}')
            report['gradient_comparison'] = dict(relative_l2=error, serial_loss=float(single[0][0]),
                                                  dual_loss=float(split[0][0]))
        start = time.perf_counter()
        model, state, total, parts = parallel.step(model, state, batch, times)
        jax.block_until_ready((model, state, parts))
        record = dict(step=step+1, elapsed_seconds=time.perf_counter()-start, loss=float(total),
                      parts=np.asarray(parts).tolist())
        if not np.isfinite(record['loss']) or not np.all(np.isfinite(record['parts'])):
            raise FloatingPointError(record)
        report['steps'].append(record)
        print(json.dumps(record), flush=True)
    report['warm_seconds_median'] = float(np.median([r['elapsed_seconds'] for r in report['steps'][1:]]))
    report['devices'] = parallel.memory()
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
