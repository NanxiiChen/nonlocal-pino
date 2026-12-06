"""Rebuild the six-case native-fit metric and replay the frozen PINO on all 64 archived query sets."""
import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np

from docs.tasks.spinodal_direct_analysis import project, reconstruction
from docs.tasks.spinodal_unseen64_fem import DRAWS, MODEL_SHA, TRAIN, arrays, digest, identity, read
from examples.confined_ch2d.operator_training import build_network, query_phase


COHORT = Path('reports/spinodal-unseen64-fem-20261129')
LEGACY = TRAIN / 'native-selected'
PUBLIC_EVALUATION = Path('artifacts/spinodal_unseen64_fem_results.json')
TIMES = np.array([0., .75, 1.5, 2.25, 3.])
# FP32 predictions may differ slightly across accelerators and XLA releases.
REPLAY_TOLERANCE = 2e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pooled(candidate, target):
    x, y = (np.asarray(field, dtype=np.float64) for field in (candidate, target))
    require(x.shape == y.shape and x.ndim == 2 and x.shape[0] == len(TIMES), 'Mismatched time-space fields')
    denominator = np.sum(y * y)
    require(denominator > 0 and np.isfinite(x).all() and np.isfinite(y).all(), 'Invalid space-time norm')
    return float(np.sqrt(np.sum(np.square(x - y)) / denominator))


def legacy_scores():
    path = LEGACY / 'report.json'
    report = read(path)
    require(report['indices'] == list(range(1025, 1031)) and report['status'] == 'passed'
            and report['checkpoint_sha256'] == MODEL_SHA, 'Wrong historical six-case report')
    rows = []
    for row in report['rows']:
        index = row['index']
        prediction = arrays(LEGACY / f'prediction-{index}.npz')
        direct = arrays(Path(row['native_field_path']))
        np.testing.assert_array_equal(direct['holes'], prediction['holes'])
        for field in (direct, prediction):
            np.testing.assert_array_equal(field['time'], TIMES)
        stencil = reconstruction(direct['points'], prediction['points'], prediction['holes'])
        native = project(direct['phi'], stencil)
        triple = [pooled(prediction['phi'], native), pooled(native, prediction['fem']),
                  pooled(prediction['phi'], prediction['fem'])]
        np.testing.assert_allclose(triple, [row['pino_to_native_equal_query'], row['direct_to_fem']['pooled'],
                                            row['fem']['pooled']], rtol=1e-12, atol=1e-15)
        rows.append({'index': index, 'points': len(prediction['points']), 'pino_to_bdf': triple[0],
                     'bdf_to_fem': triple[1], 'pino_to_fem': triple[2]})
    require([r['index'] for r in rows] == report['indices'], 'Incomplete historical sample list')
    return {'report': str(path), 'sha256': digest(path), 'cases': rows,
            'mean': {k: float(np.mean([r[k] for r in rows])) for k in ('pino_to_bdf', 'bdf_to_fem', 'pino_to_fem')}}


def protected_set(frozen, config):
    old_bank, coarse_inputs, fine_inputs, validation = map(Path, frozen['exclusion_sources'])
    protected = {identity(config.geometry.holes)}
    for row in read(old_bank)['records']:
        with np.load(old_bank.parent / f"case-{row['index']}.npz", allow_pickle=False) as bank:
            protected.add(identity(bank['holes']))
    for path in (coarse_inputs, fine_inputs):
        with path.open() as stream:
            protected.update(identity(json.loads(line)['holes']) for line in stream)
    protected.update(identity(row['holes']) for row in read(validation)['cases'])
    require(len(protected) == frozen['excluded_geometry_identities'], 'Changed exclusion bank')
    return protected


def main(output):
    frozen_path = COHORT / 'cohort-freeze.json'
    frozen, scores = read(frozen_path), read(PUBLIC_EVALUATION)
    require(frozen['status'] == 'frozen' and not frozen['model_updated'] and frozen['all_cases_retained'],
            'Invalid frozen cohort')
    np.testing.assert_array_equal(frozen['draws'], DRAWS)
    np.testing.assert_array_equal(frozen['physical_times'], TIMES)
    require(scores == read(COHORT / 'results.json') and scores['status'] == 'passed', 'Changed published evaluation')
    weights = Path(frozen['checkpoint'])
    require(digest(weights) == digest(Path(frozen['source_checkpoint'])) == MODEL_SHA
            == scores['checkpoint_sha256'] == frozen['checkpoint_sha256'], 'Frozen model hashes differ')
    config = ConfigDict(read(COHORT / 'physics-config.json'))
    excluded = protected_set(frozen, config)
    test = {identity(row['holes']) for row in frozen['cases']}
    require(len(test) == len(DRAWS) and not test.intersection(excluded), 'Duplicate or exposed geometry')
    legacy = legacy_scores()
    inputs, refs = [read(COHORT / name) for name in ('inputs-manifest.json', 'fem-manifest.json')]
    require(inputs['status'] == refs['status'] == 'passed', 'Unverified archive manifests')
    for records in (frozen['cases'], scores['rows'], inputs['cases'], refs['cases']):
        require([row['index'] for row in records] == list(DRAWS), 'Inconsistent set or order of geometries')
    nqmax = 0
    for r in refs['cases']:
        with np.load(COHORT / r['file'], allow_pickle=False) as fem:
            nqmax = max(nqmax, len(fem['points']))
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_default_matmul_precision', 'highest')
    model = eqx.tree_deserialise_leaves(weights, build_network(config, jax.random.split(jax.random.key(config.train.seed), 3)[0]))
    evaluate = eqx.filter_jit(lambda net, data, xy, t: query_phase(net, data, xy, t, config))
    rows = []
    for plan, stored, inp, ref in zip(frozen['cases'], scores['rows'], inputs['cases'], refs['cases'], strict=True):
        index = plan['index']
        for file, expected in ((stored['file'], stored['sha256']), (inp['input'], inp['input_sha256']), (ref['file'], ref['sha256'])):
            require(digest(COHORT / file) == expected, f'Archive hash changed for {file}')
        prediction, data, fem = (arrays(COHORT / file) for file in (stored['file'], inp['input'], ref['file']))
        for holes in (prediction['holes'], data['holes'], fem['holes'], inp['holes']):
            np.testing.assert_array_equal(holes, plan['holes'])
        for name in ('points', 'time', 'volumes'):
            np.testing.assert_array_equal(prediction[name], fem[name])
        np.testing.assert_array_equal(prediction['time'], TIMES)
        np.testing.assert_array_equal(prediction['fem'], fem['phi'])
        archival_error = pooled(prediction['phi'], fem['phi'])
        np.testing.assert_allclose(archival_error, stored['phase']['pooled'], atol=1e-14, rtol=0)
        xy = prediction['points']
        padded = np.pad(xy, ((0, nqmax - len(xy)), (0, 0)), mode='edge')
        graph = {k: jnp.asarray(v, dtype=jnp.int32 if k == 'neighbors' else jnp.float32)
                 for k, v in data.items() if k != 'holes'}
        replay = np.asarray(evaluate(model, graph, jnp.asarray(padded, dtype=jnp.float32),
                                     jnp.asarray(TIMES, dtype=jnp.float32)))[:, :len(xy)]
        require(replay.dtype == prediction['phi'].dtype == np.float32, 'Unexpected network dtype')
        abs_max = float(np.max(np.abs(replay - prediction['phi'])))
        rel = pooled(replay, prediction['phi'])
        require(max(rel, abs_max) <= REPLAY_TOLERANCE, f'Frozen replay differs for {index}: {rel}, {abs_max}')
        rows.append({'index': index, 'points': len(xy), 'prediction_sha256': stored['sha256'],
                     'phase_replay_relative': rel, 'phase_replay_max_absolute': abs_max})
        if len(rows) % 16 == 0:
            print(f'Checked {len(rows)}/64 frozen phase trajectories', flush=True)
    report = {'status': 'passed', 'case_count': len(rows), 'exclusion_count': len(excluded), 'overlap_count': 0,
              'checkpoint': frozen['source_checkpoint'], 'sha256': MODEL_SHA, 'step': 34000,
              'cohort': str(frozen_path), 'cohort_sha256': digest(frozen_path), 'evaluation': str(PUBLIC_EVALUATION),
              'evaluation_sha256': digest(PUBLIC_EVALUATION), 'archived_prediction_root': str(COHORT / 'predictions'),
              'historical_six': legacy, 'physical_times': TIMES.tolist(), 'device': jax.devices()[0].device_kind,
              'original_device': scores['device'], 'jax_version': jax.__version__, 'phase_replay_tolerance': REPLAY_TOLERANCE,
              'maximum_replay_relative': max(r['phase_replay_relative'] for r in rows),
              'maximum_replay_absolute': max(r['phase_replay_max_absolute'] for r in rows), 'cases': rows}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Six-case means:', legacy['mean'], 'maximum relative replay difference:', report['maximum_replay_relative'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
