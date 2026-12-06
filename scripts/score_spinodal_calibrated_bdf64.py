"""Score frozen Spinodal phase trajectories against the model's direct spatial discretization."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from docs.tasks.spinodal_direct_analysis import project, reconstruction


ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / 'reports/spinodal-unseen64-fem-20261129'
TRAIN = ROOT / 'reports/spinodal-online-cold-jvp-20261129'
PUBLIC = ROOT / 'artifacts'
IDS = list(range(2000000, 2000064))
TIMES = [0., .75, 1.5, 2.25, 3.]
COMPARISONS = ('pino_to_graph_bdf', 'graph_bdf_to_fem', 'pino_to_fem')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def errors(phase, reference):
    if phase.shape != reference.shape or phase.shape[0] != len(TIMES) or phase.ndim != 2:
        raise ValueError('Expected paired phase evaluations on five common frames')
    delta = np.subtract(phase, reference, dtype=np.float64)
    numerator = np.einsum('ti,ti->t', delta, delta)
    denominator = np.einsum('ti,ti->t', reference, reference, dtype=np.float64)
    if np.min(denominator) <= 0 or not np.isfinite([numerator, denominator]).all():
        raise ValueError('Undefined snapshot relative phase error')
    return {'pooled': float(np.sqrt(numerator.sum() / denominator.sum())),
            'by_time': np.sqrt(numerator / denominator).tolist()}


def historical():
    report = read(TRAIN / 'native-selected/report.json')
    ids, rows = report['indices'], report['rows']
    if ids != list(range(1025, 1031)) or ids != [r['index'] for r in rows]:
        raise ValueError('Unexpected original six-case diagnostic')
    return {'ids': ids, 'pino_to_graph_bdf': float(np.mean([r['pino_to_native_equal_query'] for r in rows])),
            'graph_bdf_to_fem': float(np.mean([r['direct_to_fem']['pooled'] for r in rows])),
            'pino_to_fem': float(np.mean([r['fem']['pooled'] for r in rows]))}


def score_case(case, archived, bdf_dir):
    index = case['index']
    pred_path = COHORT / 'predictions' / f'case-{index}.npz'
    native_path = bdf_dir / f'case-{index}.npz'
    if digest(pred_path) != archived['sha256'] or archived['index'] != index:
        raise ValueError(f'Changed model prediction for {index}')
    with np.load(native_path) as bdf, np.load(pred_path) as pred, np.load(COHORT / case['input']) as archived_graph:
        for key in ('holes', 'points', 'volumes'):
            np.testing.assert_array_equal(bdf[key], pred[key])
        np.testing.assert_array_equal(pred['holes'], case['holes'])
        np.testing.assert_array_equal(pred['time'], TIMES)
        np.testing.assert_array_equal(bdf['times'], TIMES)
        active = archived_graph['volumes'] > 0
        np.testing.assert_array_equal(bdf['graph_points'], archived_graph['points'][active])
        np.testing.assert_array_equal(bdf['graph_volumes'], archived_graph['volumes'][active])
        np.testing.assert_allclose(bdf['graph_phi'][0], archived_graph['initial'][active], atol=2e-13, rtol=0)
        operator = reconstruction(bdf['graph_points'], pred['points'], pred['holes'], order=2)
        direct = project(bdf['graph_phi'], operator)
        np.testing.assert_allclose(direct, bdf['direct'], rtol=0, atol=1e-12)
        phi, fem = pred['phi'], pred['fem']
        scores = dict(zip(COMPARISONS, [errors(phi, direct), errors(direct, fem), errors(phi, fem)], strict=True))
        np.testing.assert_allclose(scores['pino_to_fem']['pooled'], archived['phase']['pooled'], rtol=0, atol=2e-9)
        np.testing.assert_allclose(scores['pino_to_fem']['by_time'], archived['phase']['by_time'], rtol=0, atol=2e-9)
        return {'draw_id': index, 'queries': len(pred['points']), 'graph_nodes': int(active.sum()), **scores,
                'quadratic_cubic_reconstruction_gap': errors(bdf['direct_cubic'], direct)['pooled'],
                'pino_to_graph_bdf_cubic': errors(phi, bdf['direct_cubic'])['pooled'],
                'prediction_sha256': archived['sha256'], 'bdf_archive_sha256': digest(native_path)}


def summarize(rows, name):
    scores = np.array([r[name]['pooled'] for r in rows]); worst = int(np.argmax(scores))
    return {'mean': float(scores.mean()), 'median': float(np.median(scores)),
            'p95': float(np.quantile(scores, .95)), 'below_five': int(np.count_nonzero(scores < .05)),
            'worst': float(scores[worst]), 'worst_id': rows[worst]['draw_id'],
            'mean_by_time': np.mean([r[name]['by_time'] for r in rows], axis=0).tolist()}


def main(bdf_dir, output):
    freeze_path = COHORT / 'cohort-freeze.json'
    frozen = read(freeze_path)
    model_hash = digest(ROOT / frozen['source_checkpoint'])
    previous = read(PUBLIC / 'spinodal_unseen64_fem_results.json')
    if not (frozen['checkpoint_sha256'] == previous['checkpoint_sha256'] == model_hash
            and frozen['draws'] == IDS and [c['index'] for c in frozen['cases']] == IDS
            and not frozen['model_updated'] and frozen['physical_times'] == TIMES):
        raise ValueError('The frozen test, timestamps or checkpoint changed')
    rows = [score_case(case, row, bdf_dir) for case, row in zip(frozen['cases'], previous['rows'], strict=True)]
    runs = read(bdf_dir / 'runs.json')
    if runs['status'] != 'passed' or runs['checkpoint_sha256'] != model_hash:
        raise ValueError('Missing accepted BDF integrations on the training graph')
    for case, entry in zip(rows, runs['cases'], strict=True):
        if case['draw_id'] != entry['index'] or case['bdf_archive_sha256'] != entry['sha256']:
            raise ValueError('BDF run records and scored files differ')
    refined = [r for r in runs['cases'] if r['refined_time_relative_to_direct'] is not None]
    if len(refined) != 1 or refined[0]['index'] != runs['representative']:
        raise ValueError('Expected a time-integration sensitivity check on the declared geometry')
    checks = {'settings': runs['settings'], 'workers': runs['workers'], 'wall_seconds': runs['wall_seconds'],
              'representative_draw': runs['representative'], 'refined_time_relative_to_direct': refined[0]['refined_time_relative_to_direct'],
              'max_mass_drift': max(r['mass_drift'] for r in runs['cases']),
              'max_saved_energy_increase': max(r['energy_max_increase'] for r in runs['cases']),
              'max_operator_entry_difference': max(r['max_operator_entry_difference'] for r in runs['cases'])}
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / 'spinodal_calibrated_bdf64.csv'
    with csv_path.open('w', newline='') as stream:
        table = csv.writer(stream, lineterminator='\n'); table.writerow(['draw_id', 'query_points', 'graph_nodes',
            *COMPARISONS, 'terminal_pino_to_graph_bdf', 'pino_to_graph_bdf_cubic'])
        for r in rows:
            table.writerow([r['draw_id'], r['queries'], r['graph_nodes'], *(r[k]['pooled'] for k in COMPARISONS),
                            r['pino_to_graph_bdf']['by_time'][-1], r['pino_to_graph_bdf_cubic']])
    summary = {name: summarize(rows, name) for name in COMPARISONS}
    result = {'geometry_count': len(rows), 'model_step': 34000, 'model_sha256': model_hash,
              'cohort_freeze': str(freeze_path.relative_to(ROOT)), 'cohort_freeze_sha256': digest(freeze_path),
              'metric': 'Relative L2 across five times and all equally weighted triangle centroids per geometry, then arithmetic mean of ratios. The second named field is the denominator.',
              'field': 'phase', 'units': 'fraction', 'time': TIMES, 'reconstruction': 'Visible-neighbor quadratic weighted least squares applied to the direct graph phase only.',
              'direct_solver_checks': checks,
              'raw_direct_directory': str(bdf_dir.resolve()), 'historical_six_means': historical(), 'summary': summary,
              'mean_pino_to_graph_bdf_cubic': float(np.mean([r['pino_to_graph_bdf_cubic'] for r in rows])),
              'mean_quadratic_cubic_reconstruction_gap': float(np.mean([r['quadratic_cubic_reconstruction_gap'] for r in rows])),
              'per_geometry_csv_sha256': digest(csv_path), 'cases': rows}
    (output / 'spinodal_calibrated_bdf64.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'historical_six_means': result['historical_six_means'], 'summary': summary}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bdf-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.bdf_dir, args.output)
