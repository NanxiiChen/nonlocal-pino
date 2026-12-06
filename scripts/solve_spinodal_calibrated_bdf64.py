"""Integrate the 64 frozen Spinodal learning graphs and reconstruct on the published FEM queries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from ml_collections import ConfigDict
import numpy as np
from scipy import sparse

from docs.tasks.spinodal_cartesian_nonlocal import lattice_scale
from docs.tasks.spinodal_direct_analysis import project, reconstruction
from docs.tasks.spinodal_direct_solve import graph, sha256
from examples.confined_ch2d.native_reference import native


IDS = tuple(range(2000000, 2000064))
TIMES = np.array([0., .75, 1.5, 2.25, 3.])
MODEL = '8828f8ccf66d56c5351525533a0bf0507ee27ffbdefbfd4497c7c8e3bfa498ee'


def read(path):
    return json.loads(path.read_text())


def relative(field, reference):
    return float(np.linalg.norm(field - reference) / np.linalg.norm(reference))


def solve_case(job):
    root, dest, config, settings, source, fem_record, frozen = job
    start = time.perf_counter()
    index = frozen['index']
    graph_path, fem_path = root / source['input'], root / fem_record['file']
    if (source['index'] != index or fem_record['index'] != index or
            sha256(graph_path) != source['input_sha256'] or sha256(fem_path) != fem_record['sha256']):
        raise ValueError(f'Input file identity mismatch for {index}')
    info = source['graph_record']
    if (info['graph'] != dict(delta=settings['delta'], spacing=settings['spacing'], order=settings['quadrature_order'], kind='cartesian') or
            info['draw_id'] != index or fem_record['status'] != 'passed'):
        raise ValueError(f'Unverified archived graph or FEM queries for {index}')
    n = info['nodes']
    with np.load(graph_path) as z:
        holes = z['holes']
        np.testing.assert_array_equal(holes, frozen['holes'])
        np.testing.assert_array_equal(z['volumes'] > 0, np.arange(len(z['volumes'])) < n)
        points, volumes = z['points'][:n], z['volumes'][:n]
        columns, weights, initial = z['neighbors'][:n], z['coefficients'][:n], z['initial'][:n]
    with np.load(fem_path) as f:
        np.testing.assert_array_equal(f['time'], TIMES)
        np.testing.assert_array_equal(f['holes'], holes)
        queries, areas = f['points'], f['volumes']
    rows = np.broadcast_to(np.arange(n)[:, None], columns.shape)
    off = sparse.csr_matrix((weights.ravel(), (rows.ravel(), columns.ravel())), shape=(n, n))
    operator = sparse.diags(off.sum(axis=1).A1) - off
    expected, _, _ = graph(points, volumes, holes, settings['delta'], True)
    defect = float(np.max(np.abs((operator - expected * settings['scale']).data), initial=0.))
    if defect > 2e-10:
        raise ValueError(f'Calibrated visible graph mismatch at {index}: {defect}')
    c = ConfigDict(config)
    c.geometry.holes = holes.tolist()
    c.nl.delta = settings['delta']
    traj = native(c, points, volumes, operator, settings['max_step'], settings['rtol'])
    np.testing.assert_array_equal(traj['phi'].shape, (len(TIMES), n))
    np.testing.assert_allclose(traj['phi'][0], initial, rtol=0, atol=3e-15)
    if not np.isfinite(traj['phi']).all() or not np.isfinite(traj['mu']).all():
        raise ValueError(f'Nonfinite direct solution on {index}')
    drift = float(np.max(np.abs(traj['mass']-traj['mass'][0])))
    increase = float(np.max(np.diff(traj['energy']), initial=0.))
    if drift > 1e-9 or increase > 1e-9:
        raise ValueError(f'Invalid mass/energy trajectory for {index}')
    remap = reconstruction(points, queries, holes, order=2)
    direct = project(traj['phi'], remap)
    cubic = project(traj['phi'], reconstruction(points, queries, holes, order=3))
    tight_gap = None
    if index == IDS[0]:
        tight = native(c, points, volumes, operator, settings['max_step']/2, settings['rtol']/10)
        tight_gap = relative(project(tight['phi'], remap), direct)
        if tight_gap > 1e-5:
            raise ValueError(f'BDF refinement difference {tight_gap} exceeds the archived tolerance')
    path = dest / f'case-{index}.npz'
    np.savez_compressed(path, points=queries, volumes=areas, times=TIMES, holes=holes,
                        graph_points=points, graph_volumes=volumes, graph_phi=traj['phi'], graph_mu=traj['mu'],
                        graph_mass=traj['mass'], graph_energy=traj['energy'], direct=direct, direct_cubic=cubic)
    print(f'Completed BDF {index}: {traj["seconds"]:.2f} s', flush=True)
    return dict(index=index, file=path.name, sha256=sha256(path), input_sha256=source['input_sha256'],
                fem_sha256=fem_record['sha256'], graph_nodes=n, query_count=len(queries), scale=settings['scale'],
                max_operator_entry_difference=defect, mass_drift=drift, energy_max_increase=increase,
                bdf_seconds=traj['seconds'], total_seconds=time.perf_counter()-start,
                cubic_relative_to_quadratic=relative(cubic,direct), refined_time_relative_to_direct=tight_gap)


def main(root, baseline, output, workers):
    if workers < 1:
        raise ValueError('A positive number of workers is required')
    root, baseline, output = root.resolve(), baseline.resolve(), output.resolve()
    freeze, inputs, fem = (read(root/name) for name in ('cohort-freeze.json','inputs-manifest.json','fem-manifest.json'))
    direct = read(baseline)
    config = read(root/'physics-config.json')
    if (freeze['status'] != 'frozen' or inputs['status'] != 'passed' or fem['status'] != 'passed' or
            freeze['draws'] != list(IDS) or freeze['checkpoint_sha256'] != MODEL or sha256(root/'model.eqx') != MODEL or
            any(config[k] != direct['specification'][k] for k in ('physical','initial','geometry'))):
        raise ValueError('Unexpected checkpoint, original cohort, or physical configuration')
    for group in (freeze['cases'], inputs['cases'], fem['cases']):
        np.testing.assert_array_equal([r['index'] for r in group], IDS)
    np.testing.assert_array_equal(np.linspace(0, config['physical']['terminal_time'], config['reference']['snapshots']), TIMES)
    settings = {k: direct[k] for k in ('delta','spacing','quadrature_order','rtol','max_step','scale')}
    if tuple(settings[k] for k in ('delta','spacing','quadrature_order','rtol','max_step')) != (.016,.012,32,1e-9,.01):
        raise ValueError('Expected the original compact fine BDF settings')
    np.testing.assert_equal(settings['scale'], lattice_scale(settings['delta'], settings['spacing']))
    output.mkdir(parents=True, exist_ok=False)
    jobs = [(root, output, config, settings, source, ref, frozen) for source, ref, frozen in
            zip(inputs['cases'], fem['cases'], freeze['cases'], strict=True)]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(solve_case, jobs))
    receipt = dict(status='passed', cohort_count=len(rows), checkpoint_sha256=MODEL, original_study=str(root),
                   baseline_run=str(baseline), baseline_run_sha256=sha256(baseline),
                   manifest_sha256={s:sha256(root/s) for s in ('cohort-freeze.json','inputs-manifest.json','fem-manifest.json','physics-config.json')},
                   settings=dict(settings, atol=settings['rtol']*.01), representative=IDS[0], workers=workers,
                   wall_seconds=time.perf_counter()-start, cases=rows)
    (output/'runs.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('study','baseline-run','output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--workers', type=int, required=True)
    args = p.parse_args()
    main(args.study, args.baseline_run, args.output, args.workers)
