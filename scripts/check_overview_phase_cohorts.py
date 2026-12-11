"""Recover the current Melting and Ceramic overview metrics on their 64 test geometries."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def score(sample, pred_path, ref_path, field, times, expected):
    with np.load(pred_path) as pred, np.load(ref_path) as ref:
        keys = ('time', 'points', 'parameters') if field == 'phi' else ('times', 'points')
        for key in keys:
            np.testing.assert_array_equal(pred[key], ref[key])
        np.testing.assert_array_equal(pred[keys[0]], times)
        p, r = pred['prediction'], ref[field]
        if field == 'fields':
            p, r = p[..., 0], r[..., 0]
    if p.shape != r.shape or p.ndim != 2 or p.shape[0] != len(times):
        raise ValueError(f'Phase field dimensions differ at sample {sample}')
    difference = np.subtract(p, r, dtype=np.float64)
    numerator = np.sum(np.square(difference), axis=1)
    denominator = np.sum(np.square(r, dtype=np.float64), axis=1)
    if np.any(denominator <= 0) or not np.isfinite(numerator + denominator).all():
        raise ValueError(f'Undefined relative error at sample {sample}')
    pooled = float(np.sqrt(numerator.sum() / denominator.sum()))
    terminal = float(np.sqrt(numerator[-1] / denominator[-1]))
    np.testing.assert_allclose(pooled, expected, rtol=1e-9, atol=1e-12)
    return {'sample_id': sample, 'pooled': pooled, 'terminal': terminal}


def summarize(rows, checkpoint, source):
    if len(rows) != 64 or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Expected 64 different test geometries')
    return {'count': len(rows), 'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
            'source_report': str(source), 'source_report_sha256': digest(source),
            'pooled_mean': float(np.mean([r['pooled'] for r in rows])),
            'terminal_mean': float(np.mean([r['terminal'] for r in rows])), 'rows': rows}


def main(output):
    main_figures = read(ROOT / 'artifacts/pino_main_figures.json')['figures']
    ice_path = next(f['source_figure'] for f in main_figures if f['example'] == 'icemelting3d')
    ice = read(ice_path)
    if (ice['case'] != 'melting' or ice['count'] != 64
            or ice['reference_kind'] != 'Independent local finite differences (FD128)'):
        raise ValueError('Expected the full rolling 10k Melting cohort evaluated against local FD')
    times = np.arange(5) / 4
    rows = [score(r['index'], r['prediction'], r['reference'], 'phi', times, r['error']) for r in ice['records']]
    melting = summarize(rows, ice['checkpoint'], ice_path)
    melting['reference'] = ice['reference_kind']
    melting['reference_bank'] = str(Path(ice['records'][0]['reference']).parent)

    default = read(ROOT / 'artifacts/ceramic_execution_validation.json')['cold_validation']
    ceramic_path = Path(default['evaluation'])
    ceramic = read(ceramic_path)
    if (ceramic['status'] != 'passed' or ceramic['steps'] != 20000 or ceramic['count'] != 64
            or Path(ceramic['run']) / ceramic['checkpoint'] != Path(default['checkpoint'])
            or ceramic['reference'] != default['final_reference']):
        raise ValueError('Expected current 20k Ceramic default evaluation and independent FEM reference')
    times = np.linspace(0, 1, 11)
    rows = []
    for r in ceramic['records']:
        k = r['index']
        rows.append(score(k, ceramic_path.parent / f'prediction_{k:03d}.npz',
                          Path(ceramic['reference']) / f'case_{k:03d}.npz', 'fields', times, r['phi']))
    corrosion = summarize(rows, default['checkpoint'], ceramic_path)
    np.testing.assert_allclose(corrosion['pooled_mean'], default['statistics']['phi']['mean'], rtol=1e-10)
    result = {'metric': 'Equal-node relative phase L2 on all saved times (pooled) or the final frame (terminal). Arithmetic mean of per-geometry ratios. Units are fractions.',
              'reproduce': '.venv/bin/python -m scripts.check_overview_phase_cohorts --output artifacts/overview_phase_cohorts64.json',
              'icemelting3d': melting, 'particle_corrosion2d': corrosion}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name, cohort in (("Melting", melting), ("Ceramic", corrosion)):
        print(f"{name}: {cohort['count']} samples; pooled {cohort['pooled_mean']:.6%}, terminal {cohort['terminal_mean']:.6%}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
