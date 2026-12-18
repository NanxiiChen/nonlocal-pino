"""Audit the four seed-42 Electropolish horizon completions on CPU from saved arrays."""

import argparse
import json
from pathlib import Path

import numpy as np


HISTORY = Path('/root/autodl-tmp/tf-logs/electropolish2d/horizon-density-cold10k-20261112-02')
BASELINES = {101: HISTORY / 'runs/n101-d020', 151: HISTORY / 'runs/n151-ratio2'}
REFERENCE = Path('/root/autodl-tmp/data/electropolish2d/operator_local_test64_20261029')
TIME_INDICES = [0, *range(5, 25)]
TIMES = np.linspace(0, 1, 21)
X, Y = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, .5, 51))
REFINED = [0, 21, 42, 63]
CHANNELS = ('phi', 'c', 'channel_mean')
TRACE = ('times', 'draw_ids', 'entry_draw_ids', 'core_ids', 'core_mask',
         'ic_ids', 'dirichlet_ids', 'side_ids')


def read(path):
    return json.loads(path.read_text())


def check_config(run, baseline, nx, ratio):
    """Allow only the requested radius, its complete halo and the output path."""
    cfg = read(run / 'config.json')
    expected = read(baseline / 'config.json')
    ny = (nx + 1) // 2
    if (expected['sample']['Nx'], expected['sample']['Ny'], expected['train']['seed'],
            expected['train']['iterations']) != (nx, ny, 42, 10000):
        raise ValueError(f'{baseline}: unexpected control settings')
    np.testing.assert_allclose(expected['nl']['delta'] * (nx - 1), 2, rtol=0, atol=1e-14)
    delta = cfg['nl']['delta']
    np.testing.assert_allclose(delta * (nx - 1), ratio, rtol=0, atol=1e-14, err_msg=str(run))
    expected['nl']['delta'] = delta
    expected['log'].update(log_dir=str(run.parent), run_name=run.name)

    # Neither new radius touches a lattice shell. Count full interior offsets
    # and all directed pairs including the shorter rows at the rectangle edges.
    offsets = range(-int(ratio), int(ratio) + 1)
    bonds = [(i, j) for i in offsets for j in offsets if 0 < i*i + j*j < ratio**2]
    core = expected['sample']['K_core']
    capacity = dict(max_nodes=min(nx*ny, core*(1 + len(bonds))), max_edges=core*len(bonds))
    expected['sample']['spatial'].update(capacity)
    if cfg != expected:
        raise ValueError(f'{run}: configuration differs from the paired control')
    graph = read(run / 'operator_audit.json')
    for key, value in dict(particles=nx*ny, spacing=1/(nx-1), delta=delta,
                           edges=sum((nx-abs(i))*(ny-abs(j)) for i, j in bonds),
                           max_neighbors=len(bonds), **capacity).items():
        if graph[key] != value:
            raise ValueError(f'{run}: incorrect operator {key} ({graph[key]} versus {value})')
    np.testing.assert_allclose(graph['delta_over_h'], ratio, rtol=0, atol=1e-14)

    summary = read(run / 'summary.json')
    if (summary['run'] != str(run) or summary['iterations'] != 10000
            or summary['final']['step'] != 10000 or summary['training_uses_positive_time_labels']
            or summary['checkpoint_selection'] != 'final fixed budget; no test selection'
            or summary['spatial_sampling']['entries_used'] != 10000):
        raise ValueError(f'{run}: require completed fixed-budget training without test selection')
    return graph


def check_pairing(run, baseline, capacity):
    for name in ('model_initial.eqx', 'optimizer_initial.eqx'):
        cold = (run / name).read_bytes()
        if not cold or cold != (baseline / name).read_bytes():
            raise ValueError(f'{run}: cold-state mismatch in {name}')
    for name in ('online_coefficients.npy', 'online_accepted.npy'):
        actual = np.load(run / name)
        if actual.shape[0] != 10000 or not np.isfinite(actual).all():
            raise ValueError(f'{run}: incomplete or nonfinite {name}')
        np.testing.assert_array_equal(actual, np.load(baseline / name), strict=True,
                                      err_msg=f'{run}: {name}')
    with np.load(run / 'sampling.npz') as actual, np.load(baseline / 'sampling.npz') as control:
        for key in TRACE:
            np.testing.assert_array_equal(actual[key], control[key], strict=True,
                                          err_msg=f'{run}: {key}')
        counts = actual['nonlocal_halo_counts']
        if counts.shape != (10000,) or not np.all((counts > 0) & (counts <= capacity)):
            raise ValueError(f'{run}: invalid halo sizes')


def check_error(prediction, path, index, surface_id, nx, recorded):
    """Independently replay the two physical-field norms on the same 101x51 nodes."""
    stride = (nx - 1) // 100
    with np.load(path) as ref:
        meta = json.loads(ref['metadata_json'].item())
        if (meta['index'], meta['surface_id'], meta['nx']) != (index, surface_id, nx):
            raise ValueError(f'{path}: wrong reference case or resolution')
        np.testing.assert_array_equal(ref['time'][TIME_INDICES], TIMES, err_msg=str(path))
        np.testing.assert_array_equal(ref['X'][::stride, ::stride], X, err_msg=str(path))
        np.testing.assert_array_equal(ref['Y'][::stride, ::stride], Y, err_msg=str(path))
        target = ref['fields'][TIME_INDICES, ::stride, ::stride]
    if target.shape != prediction.shape or not np.isfinite(target).all():
        raise ValueError(f'{path}: invalid reference field')

    # Sum over flattened scalar channels, independently of the original
    # evaluator's joint reduction over the leading three axes.
    def squared_norms(fields):
        return np.array([np.sum(np.square(fields[..., k].ravel())) for k in (0, 1)])

    numerator, denominator = squared_norms(prediction - target), squared_norms(target)
    if not np.all(denominator > 0):
        raise ValueError(f'{path}: zero reference norm')
    errors = np.sqrt(numerator / denominator)
    np.testing.assert_allclose([numerator, denominator],
                               [recorded['numerator_squared'], recorded['denominator_squared']],
                               rtol=2e-12, atol=1e-14, err_msg=str(path))
    np.testing.assert_allclose([*errors, errors.mean()], [recorded[k] for k in CHANNELS],
                               rtol=2e-12, atol=1e-14, err_msg=str(path))


def check_evaluation(run, baseline):
    evaluation = read(run / 'evaluation64.json')
    control = read(baseline / 'evaluation64.json')
    checkpoint = run / 'model_final.eqx'
    if (evaluation['run'] != str(run) or evaluation['checkpoint'] != str(checkpoint)
            or checkpoint.stat().st_size == 0 or evaluation['steps'] != 10000
            or evaluation['count'] != 64 or evaluation['ddof'] != 1
            or evaluation['metric'] != control['metric']
            or evaluation['time_indices'] != TIME_INDICES or control['time_indices'] != TIME_INDICES):
        raise ValueError(f'{run}: unexpected evaluation identity, budget or metric')
    rows = evaluation['records']
    ids = [r['surface_id'] for r in control['records']]
    if len(ids) != 64 or len(set(ids)) != 64 or len(rows) != 64:
        raise ValueError(f'{run}: expected all 64 distinct held-out cases')
    with np.load(run / 'evaluation64.npz') as data:
        for key, wanted in (('time', TIMES), ('X', X), ('Y', Y), ('surface_ids', ids)):
            np.testing.assert_array_equal(data[key], wanted, err_msg=f'{run}: {key}')
        predictions = data['prediction']
    if predictions.shape != (64, 21, 51, 101, 2) or not np.isfinite(predictions).all():
        raise ValueError(f'{run}: invalid prediction array')
    for i, (row, surface_id, pred) in enumerate(zip(rows, ids, predictions, strict=True)):
        directory = REFERENCE / f'condition_{i:03d}'
        path = directory / 'local101.npz'
        if ((row['index'], row['surface_id'], row['reference']) != (i, surface_id, str(path))
                or control['records'][i]['reference'] != str(path)
                or ('refinement' in row) != (i in REFINED)):
            raise ValueError(f'{run}: unmatched evaluation case {i}')
        prediction = pred.astype(np.float64)
        check_error(prediction, path, i, surface_id, 101, row)
        if i in REFINED:
            for nx in (201, 401):
                check_error(prediction, directory / f'local{nx}.npz', i, surface_id, nx,
                            row['refinement'][str(nx)])
    values = {k: np.array([r[k] for r in rows]) for k in CHANNELS}
    stats = {}
    for key, scores in values.items():
        stats[key] = dict(mean=float(scores.mean()), std=float(scores.std(ddof=1)))
        for stat, value in stats[key].items():
            np.testing.assert_allclose(value, evaluation['statistics'][key][stat],
                                       rtol=1e-13, err_msg=f'{run}: {key} {stat}')
    refined = {str(nx): [rows[i]['refinement'][str(nx)]['channel_mean'] for i in REFINED]
               for nx in (201, 401)}
    return dict(statistics=stats, scores=values['channel_mean'].tolist(),
                channels=np.column_stack((values['phi'], values['c'])).tolist(),
                refined_scores=refined, surface_ids=ids, checkpoint=str(checkpoint),
                evaluation=str(run / 'evaluation64.json'))


def audit(root):
    records = {}
    for nx, baseline in BASELINES.items():
        for code in (175, 225):
            name = f'n{nx}-ratio{code}'
            run = root / 'runs' / name
            graph = check_config(run, baseline, nx, code / 100)
            check_pairing(run, baseline, graph['max_nodes'])
            result = check_evaluation(run, baseline)
            records[name] = dict(name=name, run=str(run), config=str(run / 'config.json'),
                                 paired_baseline=str(baseline), ratio=code / 100,
                                 particles=graph['particles'], delta=graph['delta'],
                                 audit=graph, **result)
            print(name, result['statistics']['channel_mean'], flush=True)
    receipt = dict(status='passed', seed=42, steps=10000, count=64, reference=str(REFERENCE),
                   evaluation_times=TIMES.tolist(), refinement_indices=REFINED,
                   channels=['phi', 'c'], metric='mean of two pooled relative L2 errors per case',
                   ddof=1, cold_state='initial model and optimizer bytes match each same-grid control',
                   matched_sampling=list(TRACE) + ['online_coefficients', 'online_accepted'],
                   caveat='Same-grid draws match. Halo sizes and FP32 operations can differ.',
                   records=records)
    temporary = root / 'audit.json.partial'
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    temporary.replace(root / 'audit.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    audit(parser.parse_args().root.resolve(strict=True))
