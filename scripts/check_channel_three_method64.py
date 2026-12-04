"""Check the published channel scores against the three raw prediction archives and FEM fields."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / 'assets/pino-case-coverage'
EVALUATION = ROOT / 'artifacts/channel_three_method64.json'
FIGURE = ROOT / 'assets/pino-studies/channel_nsch2d_three_method_distribution64'
FIELDS = {'phi': (0, (0,)), 'velocity': (1, (2, 3)), 'pressure': (1, (4,)), 'chemical': (1, (1,))}
METHODS = ('nonlocal', 'local_ad', 'fem')
TIMES = np.arange(13, dtype=float) / 2


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def file_info(path):
    return {'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'bytes': path.stat().st_size}


def squared_norms(value, target):
    """Sum per-time, per-component squared norms on the original physical query points."""
    if value.shape != target.shape or target.shape != (13, 3840, 5):
        raise ValueError(f'Unexpected field shapes: {value.shape}, {target.shape}')
    delta = np.subtract(value, target, dtype=np.float64)
    num = np.einsum('tpj,tpj->tj', delta, delta)
    den = np.einsum('tpj,tpj->tj', target, target, dtype=np.float64)
    result = {}
    for field, (begin, components) in FIELDS.items():
        n, d = (float(array[begin:, components].sum()) for array in (num, den))
        if not np.isfinite([n, d]).all() or d <= 0:
            raise ValueError(f'Invalid {field} field on physical query grid')
        result[field] = (n, d, float(np.sqrt(n / d)))
    return result


def read_references(predictions, sources):
    refinements = {name: {field: [] for field in FIELDS} for name in ('space', 'time')}
    fine_fields = []
    for idx, source in enumerate(sources):
        path = Path(source['source'])
        if source['sample_number'] != idx + 1 or source['draw_id'] != idx + 3 or sha(path) != source['source_sha256']:
            raise ValueError(f'Unexpected FEM source for sample {idx + 1}')
        with np.load(path) as fine:
            reference, xy, amps = (fine[k] for k in ('fields', 'points', 'amplitudes'))
            np.testing.assert_array_equal(fine['time'], TIMES)
        for prediction in predictions.values():
            np.testing.assert_array_equal(prediction['points'][idx], xy)
            np.testing.assert_array_equal(prediction['amplitudes'][idx], amps)
        fine_fields.append(reference)
        for direction, tag in (('space', 'coarse'), ('time', 'time')):
            with np.load(path.with_name(f'bdf-{tag}.npz')) as other:
                for key, expected in (('time', TIMES), ('points', xy), ('amplitudes', amps)):
                    np.testing.assert_array_equal(other[key], expected)
                scores = squared_norms(other['fields'], reference)
            for field in FIELDS:
                refinements[direction][field].append(scores[field][2])
    summary = {}
    for direction, fields in refinements.items():
        summary[direction] = {field: {'mean': float(np.mean(vals)), 'min': min(vals), 'max': max(vals),
                                      'max_sample': int(np.argmax(vals)) + 1} for field, vals in fields.items()}
    return fine_fields, summary


def main():
    report = json.loads(EVALUATION.read_text())
    if report['status'] != 'passed' or report['sample_count'] != 64 or tuple(a['method'] for a in report['arms']) != METHODS:
        raise ValueError('Expected three frozen methods on the 64 registered geometries')
    with FIGURE.with_suffix('.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    keys = [(int(row['sample_number']), int(row['draw_id']), row['method']) for row in rows]
    if keys != [(i, i + 2, method) for i in range(1, 65) for method in METHODS]:
        raise ValueError('Published table must contain one ordered row per geometry and method')
    by_key = dict(zip(keys, rows, strict=True))
    predictions = {}
    for arm in report['arms']:
        path = Path(arm['prediction_archive'])
        if sha(path) != arm['prediction_sha256']:
            raise ValueError(f'Changed prediction archive: {path}')
        with np.load(path) as raw:
            for key, expected in (('sample_numbers', np.arange(1, 65)), ('ids', np.arange(3, 67)), ('times', TIMES)):
                np.testing.assert_array_equal(raw[key], expected)
            predictions[arm['method']] = {k: raw[k] for k in ('points', 'amplitudes', 'fields')}
    ranking = json.loads((COVERAGE / 'channel-ranked64.json').read_text())
    if len(ranking['sources']) != 64:
        raise ValueError('Expected 64 independent reference series')
    fields, refinement = read_references(predictions, ranking['sources'])
    max_gap = 0.
    for arm in report['arms']:
        method = arm['method']
        raw = predictions[method]['fields']
        for i, (case, predicted, reference) in enumerate(zip(arm['cases'], raw, fields, strict=True), start=1):
            row = by_key[(i, i + 2, method)]
            if (case['sample_number'], case['draw_id']) != (i, i + 2):
                raise ValueError('Case identity mismatch')
            for field, result in squared_norms(predicted, reference).items():
                norm = case['norms'][field]
                np.testing.assert_allclose(result, [norm[k] for k in ('numerator', 'denominator', 'error')], rtol=1e-12, atol=0)
                published = [float(row[f'{field}_relative_l2']), case['errors'][field]]
                np.testing.assert_allclose(published, result[2], rtol=1e-12, atol=0)
                max_gap = max(max_gap, max(abs(x - result[2]) for x in published))
    outputs = {fmt: file_info(FIGURE.with_suffix(f'.{fmt}')) for fmt in ('pdf', 'png', 'csv')}
    outputs['evaluation'] = file_info(EVALUATION)
    receipt = {'status': 'passed', 'geometries': 64, 'checkpoints': 3, 'verified_field_errors': 768,
               'fem_trajectories': 192, 'physical_points_per_geometry': 3840, 'times': TIMES.tolist(),
               'units': 'fraction', 'maximum_absolute_score_discrepancy': max_gap,
               'reference_refinement_metric': 'Relative to the fine solution on the same equally weighted physical points and model scoring times. Arithmetic mean of geometry-wise ratios. Space changes the mesh at fixed refined dt; time changes dt on the fine mesh.',
               'reference_refinement': refinement, 'outputs': outputs}
    path = ROOT / 'artifacts/channel_three_method64_validation.json'
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(f'Verified {len(rows)} paired rows, 768 field errors and 192 reference trajectories. Largest absolute discrepancy: {max_gap:.2e}')


if __name__ == '__main__':
    main()
