"""Final temporal comparisons, including the applicable25interval follow-up.

Requires completed cold trainings and independent64case audits. No inference,
partial-data plot, synthetic endpoint or historical-device timing is inserted.
"""
import argparse
import json
from pathlib import Path
import platform

import numpy as np

from scripts.render_electro_time_derivatives import ARMS, COLORS, load, read, render_records


def add_coarse25(result, journal, cohort, primary, bundle):
    state = read(bundle/'journal.json')
    stages = state['stages']
    if (state['status'] != 'complete' or Path(state['primary']).resolve() != primary.resolve()
            or state['gpu'] != journal['gpu']
            or [s['name'] for s in stages] != ['train-bdf25','audit-bdf25']
            or any(s['status'] != 'passed' or s['exit_code'] != 0 for s in stages)):
        raise ValueError('Require the completed same-device25interval training and audit')
    final = read(bundle/'results.json')
    if (final['status'] != 'passed' or final['primary'] != state['primary']
            or final['gpu'] != state['gpu']):
        raise ValueError('The25interval report does not match its owner')
    item = final['result']
    run = Path(item['run'])
    report = read(run/'time_derivative_audit.json')
    for key, value in report.items():
        if item[key] != value:
            raise ValueError('The25interval report differs from its audit: '+key)
    e = np.asarray(item['channel_errors'],dtype=float)
    derivative = dict(kind='bdf2',intervals=25,startup='backward_euler',sampling='uniform_nodes')
    if (str(run) != state['run'] or item['status'] != 'passed' or item['arm'] != 'bdf25'
            or item['steps'] != 15000 or item['sample_count'] != 64 or e.shape != (64,2)
            or not np.isfinite(e).all() or np.any(e < 0)
            or item['time_derivative'] != derivative
            or not item['identical_initialization_and_spatial_condition_draws']
            or not item['canonical_time_draw_replay_passed']):
        raise ValueError('Incomplete25interval final64case evidence')
    np.testing.assert_allclose(e.mean(0),item['channel_means'],rtol=0,atol=1e-14)
    np.testing.assert_allclose([e.mean(),e.mean(1).std(ddof=1)],
                              [item['mean'],item['sample_std']],rtol=0,atol=1e-14)
    if (item['cold_process_seconds'] != stages[0]['seconds']
            or not np.isfinite(item['cold_process_seconds']) or item['cold_process_seconds'] <= 0):
        raise ValueError('Require the measured25interval launch-through-exit cost')
    baseline = Path(journal['runs']['jvp'])
    if Path(state['baseline']).resolve() != baseline.resolve():
        raise ValueError('The25interval arm uses another JVP control')
    config = read(run/'config.json')
    other = read(baseline/'config.json')
    if config.pop('time_discretization') != derivative:
        raise ValueError('Unexpected25interval configuration')
    for c in (config,other):
        c['log'].pop('run_name')
    if config != other or read(run/'local_monitor.json') != cohort:
        raise ValueError('The25interval recipe or test cohort differs')
    files = sorted(str(f.relative_to(run/'source')) for f in (run/'source').rglob('*.py'))
    other_files = sorted(str(f.relative_to(baseline/'source')) for f in (baseline/'source').rglob('*.py'))
    if files != other_files:
        raise ValueError('The25interval source file list differs')
    for name in files:
        if (run/'source'/name).read_bytes() != (baseline/'source'/name).read_bytes():
            raise ValueError('The25interval saved numerical source differs: '+name)
    timing, memory = read(run/'timing.json'), read(run/'memory.json')
    item['resources'] = dict(
        first_update_compile_and_call_seconds=timing['first_update_compile_and_call_seconds'],
        warm_nonrefresh_median_seconds=timing['warm_nonrefresh_median_seconds'],
        warm_refresh_median_seconds=timing['warm_refresh_median_seconds'],
        active_peak_gib=max(r['allocator_stats']['peak_bytes_in_use'] for r in memory)/2**30,
        timing=str(run/'timing.json'),memory=str(run/'memory.json'))
    result['results'].insert(1,item)
    return result,journal,cohort


def load_melting(bundle):
    journal = read(bundle/'journal.json')
    if journal['status'] != 'complete':
        raise ValueError('Require all five final Melting trainings and64case audits before plotting')
    stages = journal['stages']
    expected = ['train-probe-bdf200'] + [n+'-'+a for a in ARMS for n in ('train','audit')]
    if ([s['name'] for s in stages] != expected or journal['iterations'] != 10000
            or journal['sampled_endpoints_per_update'] != 8 or journal['concurrent_training']
            or any(s['status'] != 'passed' or s['exit_code'] != 0 for s in stages)):
        raise ValueError('Require the declared serial cold10k Melting study')
    result = read(bundle/'results.json')
    if (result['status'] != 'passed' or result['example'] != 'icemelting3d'
            or result['gpu'] != journal['gpu'] or result['reference'] != journal['reference']
            or [r['arm'] for r in result['results']] != list(ARMS)):
        raise ValueError('Melting report does not match the completed owner')
    baseline = Path(journal['runs']['jvp'])
    normalized, shared_files = None,None
    preflight = read(bundle/'preflight.json')
    if (preflight['status'] != 'passed' or preflight['test_ids'] != list(range(2,66))
            or preflight['test_count'] != 64 or preflight['points_per_sample'] != 24**3
            or preflight['times'] != [0.,.25,.5,.75,1.]):
        raise ValueError('Require the declared64case native5time volumetric cohort')
    for arm,item in zip(ARMS,result['results'],strict=True):
        run = Path(item['run'])
        report = read(run/'time_derivative_audit.json')
        for key,value in report.items():
            if item[key] != value:
                raise ValueError('Melting results/audit mismatch: '+arm+'/'+key)
        e = np.asarray(item['channel_errors'],dtype=float)
        if (str(run) != journal['runs'][arm] or item['status'] != 'passed'
                or item['steps'] != 10000 or item['sample_count'] != 64 or e.shape != (64,1)
                or item['test_ids'] != preflight['test_ids'] or item['channels'] != ['phi']
                or item['reference'] != journal['reference'] or item['reference_kind'] != 'native_nonlocal_graph'
                or not np.isfinite(e).all() or np.any(e < 0)
                or not item['identical_initialization_and_spatial_condition_draws']
                or not item['canonical_time_draw_replay_passed']):
            raise ValueError('Incomplete Melting final64case physical-field evidence')
        np.testing.assert_allclose(e.mean(0),item['channel_means'],rtol=0,atol=1e-14)
        np.testing.assert_allclose([e.mean(),e.mean(1).std(ddof=1)],
                                  [item['mean'],item['sample_std']],rtol=0,atol=1e-14)
        training = next(s for s in stages if s['name'] == 'train-'+arm)
        if (item['cold_process_seconds'] != training['seconds']
                or not np.isfinite(training['seconds']) or training['seconds'] <= 0):
            raise ValueError('Require the actual Melting launch-through-exit time')
        config = read(run/'config.json')
        derivative = config.pop('time_discretization') if 'time_discretization' in config else dict(kind='jvp')
        expected_derivative = dict(kind='jvp') if arm=='jvp' else dict(
            kind='bdf2',intervals=int(arm[3:]),startup='backward_euler',sampling='uniform_nodes')
        if derivative != expected_derivative or item['time_derivative'] != expected_derivative:
            raise ValueError('Unexpected Melting temporal discretization')
        config['log'].pop('run_name')
        files = sorted(str(f.relative_to(run/'source')) for f in (run/'source').rglob('*.py'))
        if normalized is None:
            normalized,shared_files = config,files
        elif config != normalized or files != shared_files:
            raise ValueError('Melting recipe or numerical source file list differs')
        for name in files:
            if (run/'source'/name).read_bytes() != (baseline/'source'/name).read_bytes():
                raise ValueError('Melting numerical source differs: '+name)
        summary,timing = read(run/'summary.json'),read(run/'timing.json')
        updates = np.asarray(timing['update_seconds'],dtype=float)
        if updates.shape != (10000,) or not np.isfinite(updates).all() or np.any(updates <= 0):
            raise ValueError('Missing Melting measured update times')
        item['resources'] = dict(first_update_compile_and_call_seconds=float(updates[0]),
            warm_median_update_seconds=float(np.median(updates[1:])),
            active_peak_gib=summary['peak_active_GiB'],timing=str(run/'timing.json'),
            summary=str(run/'summary.json'))
    cohort = dict(indices=preflight['test_ids'],times=preflight['times'],
        points_per_sample=preflight['points_per_sample'],reference=journal['reference'],
        reference_kind=journal['reference_kind'],channels=['phi'])
    return result,journal,cohort


def add_melting_coarse25(result,journal,cohort,primary,bundle):
    state = read(bundle/'journal.json')
    stages = state['stages']
    if (state['status'] != 'complete' or Path(state['primary']).resolve() != primary.resolve()
            or state['gpu'] != journal['gpu']
            or [s['name'] for s in stages] != ['train-bdf25','audit-bdf25']
            or any(s['status'] != 'passed' or s['exit_code'] != 0 for s in stages)):
        raise ValueError('Require the completed same-device Melting25training and audit')
    final = read(bundle/'results.json')
    if (final['status'] != 'passed' or final['example'] != 'icemelting3d'
            or final['primary'] != state['primary'] or final['gpu'] != journal['gpu']):
        raise ValueError('Melting25report differs from its owner')
    item = final['result'];run = Path(item['run'])
    for key,value in read(run/'time_derivative_audit.json').items():
        if item[key] != value:
            raise ValueError('Melting25result differs from its audit: '+key)
    e = np.asarray(item['channel_errors'],dtype=float)
    derivative = dict(kind='bdf2',intervals=25,startup='backward_euler',sampling='uniform_nodes')
    if (str(run) != state['run'] or item['status'] != 'passed' or item['arm'] != 'bdf25'
            or item['steps'] != 10000 or item['sample_count'] != 64 or e.shape != (64,1)
            or item['test_ids'] != cohort['indices'] or item['channels'] != ['phi']
            or item['reference'] != cohort['reference'] or item['reference_kind'] != 'native_nonlocal_graph'
            or item['time_derivative'] != derivative or item['maximum_initial_field_difference'] != 0.
            or not np.isfinite(e).all() or np.any(e < 0)
            or not item['identical_initialization_and_spatial_condition_draws']
            or not item['canonical_time_draw_replay_passed']):
        raise ValueError('Incomplete Melting25final64case evidence')
    np.testing.assert_allclose(e.mean(0),item['channel_means'],rtol=0,atol=1e-14)
    np.testing.assert_allclose([e.mean(),e.mean(1).std(ddof=1)],
                              [item['mean'],item['sample_std']],rtol=0,atol=1e-14)
    if (item['cold_process_seconds'] != stages[0]['seconds']
            or not np.isfinite(item['cold_process_seconds']) or item['cold_process_seconds'] <= 0):
        raise ValueError('Require measured Melting25complete cold time')
    baseline = Path(journal['runs']['jvp'])
    if Path(state['baseline']).resolve() != baseline.resolve():
        raise ValueError('Melting25uses another JVP control')
    config,other = read(run/'config.json'),read(baseline/'config.json')
    if config.pop('time_discretization') != derivative:
        raise ValueError('Unexpected Melting25time configuration')
    for c in (config,other):
        c['log'].pop('run_name')
    if config != other or read(run/'monitoring.json') != read(baseline/'monitoring.json'):
        raise ValueError('Melting25physical recipe or monitored cohort differs')
    files = sorted(str(f.relative_to(run/'source')) for f in (run/'source').rglob('*.py'))
    if files != sorted(str(f.relative_to(baseline/'source')) for f in (baseline/'source').rglob('*.py')):
        raise ValueError('Melting25source file list differs')
    for name in files:
        if (run/'source'/name).read_bytes() != (baseline/'source'/name).read_bytes():
            raise ValueError('Melting25numerical source differs: '+name)
    summary,timing = read(run/'summary.json'),read(run/'timing.json')
    updates = np.asarray(timing['update_seconds'],dtype=float)
    if updates.shape != (10000,) or not np.isfinite(updates).all() or np.any(updates <= 0):
        raise ValueError('Missing Melting25measured update times')
    item['resources'] = dict(first_update_compile_and_call_seconds=float(updates[0]),
        warm_median_update_seconds=float(np.median(updates[1:])),active_peak_gib=summary['peak_active_GiB'],
        timing=str(run/'timing.json'),summary=str(run/'summary.json'))
    result['results'].insert(1,item)
    return result,journal,cohort


def load_ceramic(bundle):
    journal = read(bundle/'journal.json')
    if journal['status'] != 'complete':
        raise ValueError('Require all six final Ceramic trainings and64case audits before plotting')
    arms = ('jvp','bdf50','bdf100','bdf150','bdf200','bdf25')
    expected = ['train-probe-bdf200']+[n+'-'+a for a in arms for n in ('train','inputs','infer','audit')]
    stages = journal['stages']
    if ([s['name'] for s in stages] != expected or journal['iterations'] != 20000
            or journal['sampled_endpoints_per_update'] != 32 or journal['concurrent_training']
            or any(s['status'] != 'passed' or s['exit_code'] != 0 for s in stages)):
        raise ValueError('Require the complete serial cold20k Ceramic study')
    result = read(bundle/'results.json')
    if (result['status'] != 'passed' or result['example'] != 'particle_corrosion2d'
            or result['gpu'] != journal['gpu']
            or [r['arm'] for r in result['results']] != list(arms)):
        raise ValueError('Ceramic results differ from their owner')
    cohort = read(bundle/'preflight.json')
    if (cohort['status'] != 'passed' or cohort['test_count'] != 64
            or cohort['test_ids'] != list(range(64)) or len(cohort['times']) != 11
            or len(cohort['node_counts']) != 64 or min(cohort['node_counts']) <= 0
            or cohort['reference_kind'] != 'local_FEM'):
        raise ValueError('Require the declared64local-FEM/11time cohort')
    baseline = Path(journal['runs']['jvp']);normalized,shared_files = None,None
    for arm,item in zip(arms,result['results'],strict=True):
        run = Path(item['run']);audit = read(run/'time_derivative_audit.json')
        for key,value in audit.items():
            if item[key] != value:
                raise ValueError('Ceramic results/audit mismatch: '+arm+'/'+key)
        e = np.asarray(item['channel_errors'],dtype=float)
        if (str(run) != journal['runs'][arm] or item['status'] != 'passed'
                or item['steps'] != 20000 or item['sample_count'] != 64 or e.shape != (64,2)
                or item['channels'] != ['phi','c'] or item['test_ids'] != list(range(64))
                or item['reference'] != journal['reference'] or item['reference_kind'] != 'local_FEM'
                or not np.isfinite(e).all() or np.any(e < 0)
                or not item['identical_initialization_and_spatial_condition_draws']
                or not item['canonical_time_draw_replay_passed'] or not item['all41observations_use64tests']):
            raise ValueError('Incomplete Ceramic64case physical-channel evidence')
        np.testing.assert_allclose(e.mean(0),item['channel_means'],rtol=0,atol=1e-14)
        np.testing.assert_allclose([e.mean(),e.mean(1).std(ddof=1)],
                                  [item['mean'],item['sample_std']],rtol=0,atol=1e-14)
        training = next(s for s in stages if s['name']=='train-'+arm)
        if (item['cold_process_seconds'] != training['seconds']
                or not np.isfinite(training['seconds']) or training['seconds'] <= 0):
            raise ValueError('Require actual complete Ceramic cold clocks')
        config = read(run/'config.json')
        derivative = config.pop('time_discretization') if 'time_discretization' in config else dict(kind='jvp')
        expected_derivative = dict(kind='jvp') if arm=='jvp' else dict(
            kind='bdf2',intervals=int(arm[3:]),startup='backward_euler',sampling='uniform_nodes',
            evaluation='core_history')
        if derivative != expected_derivative or item['time_derivative'] != expected_derivative:
            raise ValueError('Unexpected Ceramic temporal discretization')
        files = sorted(str(f.relative_to(run/'source')) for f in (run/'source').rglob('*.py'))
        if normalized is None:
            normalized,shared_files = config,files
        elif config != normalized or files != shared_files:
            raise ValueError('Ceramic recipe or numerical source lists differ')
        for name in files:
            if (run/'source'/name).read_bytes() != (baseline/'source'/name).read_bytes():
                raise ValueError('Ceramic numerical source differs: '+name)
        pool,inference = read(run/'online_validation.json'),read(run/'final_inference_validation.json')
        if (pool['status'] != 'passed' or pool['updates'] != 20000 or pool['evaluation_overlap'] != 0
                or inference['status'] != 'passed' or inference['sample_count'] != 64):
            raise ValueError('Require independent rolling-input/final-weight audits')
        np.testing.assert_allclose(e,inference['channel_errors'],rtol=2e-12,atol=2e-14)
        rows = [json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()]
        if ([r['step'] for r in rows] != list(range(0,20001,500))
                or any(len(r['conditions']) != 64 for r in rows)):
            raise ValueError('Incomplete all64case Ceramic monitoring')
        timing,memory = read(run/'timing.json'),read(run/'memory.json')
        updates = np.asarray(timing['update_seconds'],dtype=float)
        if updates.shape != (20000,) or not np.isfinite(updates).all() or np.any(updates <= 0):
            raise ValueError('Missing Ceramic actual update timings')
        indices = np.arange(20000)
        item['resources'] = dict(first_update_compile_and_call_seconds=float(updates[0]),
            warm_nonrefresh_median_seconds=float(np.median(updates[(indices>0)&(indices%25!=0)])),
            warm_refresh_median_seconds=float(np.median(updates[(indices>0)&(indices%25==0)])),
            active_peak_gib=max(r['allocator']['peak_bytes_in_use'] for r in memory)/2**30,
            timing=str(run/'timing.json'),memory=str(run/'memory.json'))
    by_arm = {r['arm']:r for r in result['results']}
    result['results'] = [by_arm['jvp']]+[by_arm['bdf'+str(n)] for n in (25,50,100,150,200)]
    cohort.update(indices=cohort['test_ids'],reference=journal['reference'],channels=['phi','c'])
    return result,journal,cohort


def render_ceramic_accuracy(result, journal, cohort, bundle, output, reproduction):
    """Final error distributions and paired ratios for the four finer grids."""
    import matplotlib
    from scripts.pino_comparison_plot import FONT, draw_log_violin, log_axis, save, style
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter
    import scipy

    output.mkdir(parents=True, exist_ok=False)
    size = [170, 64]
    positions = np.arange(len(result['results']), dtype=float)
    positions[1:] += .22
    labels, violins, paired_violins = [], [], []
    with matplotlib.rc_context(style()):
        fig, (overview, paired) = plt.subplots(1, 2, figsize=np.asarray(size)/25.4,
                                               gridspec_kw={'width_ratios': (1.15, 1)})
        fig.subplots_adjust(left=.091, right=.984, bottom=.21, top=.91, wspace=.32)
        for ax, panel in zip((overview, paired), ('(a)', '(b)'), strict=True):
            log_axis(ax)
            ax.spines[['top', 'right']].set_visible(False)
            ax.text(-.15, 1.03, panel, transform=ax.transAxes, fontsize=7)
        overview.set_ylabel('Rel. L² error')
        for position, item in zip(positions, result['results'], strict=True):
            derivative = item['time_derivative']
            is_jvp = derivative['kind'] == 'jvp'
            label = 'JVP' if is_jvp else str(derivative['intervals'])
            color = COLORS['jvp' if is_jvp else 'bdf2']
            values = np.asarray(item['channel_errors'], dtype=float).mean(axis=1)
            np.testing.assert_allclose([values.mean(), values.std(ddof=1)],
                                       [item['mean'], item['sample_std']], rtol=0, atol=1e-14)
            labels.append(label)
            violins.append(dict(arm=item['arm'], label=label, color=color,
                                **draw_log_violin(overview, values, position, color)))
        overview.set_xticks(positions, labels)
        overview.set_xlim(positions[0]-.52, positions[-1]+.52)
        overview.text(positions[1:].mean(), -.12, 'BDF2 time intervals', ha='center', va='top',
                      transform=overview.get_xaxis_transform(), fontsize=7)

        # load_ceramic verifies identical ordered test IDs for every arm.
        jvp_errors = np.asarray(violins[0]['raw_values'])
        paired.axhline(1, color=COLORS['jvp'], lw=.75, ls=(0, (3, 2)), zorder=1)
        # The 25-interval outcome remains visible in the overview.
        for position, violin in enumerate(violins[2:]):
            ratios = np.asarray(violin['raw_values']) / jvp_errors
            paired_violins.append(dict(arm=violin['arm'], label=violin['label'],
                sample_count_below_jvp=int(np.count_nonzero(ratios < 1)),
                **draw_log_violin(paired, ratios, position, COLORS['bdf2'])))
        paired.set_xticks(range(len(paired_violins)), labels[2:])
        paired.margins(x=.13)
        paired.set_xlabel('BDF2 time intervals')
        paired.set_ylabel('Error / JVP error')
        paired.yaxis.set_major_locator(FixedLocator([.90, .95, 1., 1.05, 1.10, 1.20, 1.30]))
        paired.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        figure = save(fig, output/'particle_corrosion2d_time_derivatives', size,
                      edit_label=('JVP', 'Time JVP'))

    record = dict(status='passed', example=result['example'], figure=figure,
        source_bundle=str(bundle), data=str(bundle/'results.json'), journal=str(bundle/'journal.json'),
        cohort=cohort, seed=journal['seed'], steps=result['results'][0]['steps'],
        metric='Per-sample arithmetic mean over physical phi and c of equal-point space-time relative L2',
        kde=dict(space='log10', bandwidth='Scott', tail_bandwidths=3, grid_points=256,
                 equal_maximum_width=True, quartiles=[.25, .5, .75]),
        yscale='log', display_multiplier=1, colors=COLORS, font=str(FONT),
        versions=dict(python=platform.python_version(), matplotlib=matplotlib.__version__,
                      numpy=np.__version__, scipy=scipy.__version__),
        violins=violins, paired_violins=paired_violins,
        paired_metric='BDF2 sample error divided by JVP sample error for the same test ID',
        paired_baseline=1, reproduction=reproduction)
    (output/'provenance.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status='passed', pdf=figure['pdf'], png=figure['png'])))


def render(bundle,output,*,example,coarse_bundle,accuracy_only=False):
    if accuracy_only and example != 'particle_corrosion2d':
        raise ValueError('The accuracy violin is available for ceramic corrosion')
    if example=='electropolish2d':
        if coarse_bundle is None:
            raise ValueError('The complete Electropolish report must include the25interval follow-up')
        result,journal,cohort = add_coarse25(*load(bundle),bundle,coarse_bundle)
        bundles = [bundle,coarse_bundle]
    elif example=='icemelting3d':
        if coarse_bundle is None:
            raise ValueError('The complete Melting report must include the applicable25interval follow-up')
        result,journal,cohort = add_melting_coarse25(*load_melting(bundle),bundle,coarse_bundle)
        bundles = [bundle,coarse_bundle]
    elif example=='particle_corrosion2d':
        if coarse_bundle is not None:
            raise ValueError('Ceramic25is part of its main six-arm study')
        result,journal,cohort = load_ceramic(bundle)
        bundles = [bundle]
    else:
        raise ValueError('Unsupported temporal-study example: '+example)
    command = ('PYTHONPATH=/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_pino_time_derivatives '
               f'--example {example} --bundle {bundle}')
    if coarse_bundle is not None:
        command += f' --coarse-bundle {coarse_bundle}'
    if accuracy_only:
        render_ceramic_accuracy(result, journal, cohort, bundle, output,
                                command+' --accuracy-only --output NEW_DIRECTORY')
        return
    render_records(result,journal,cohort,output,example=example,source_bundles=bundles,
                   reproduction=command+' --output NEW_DIRECTORY')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example',required=True,choices=('electropolish2d','icemelting3d','particle_corrosion2d'))
    parser.add_argument('--bundle',required=True,type=Path)
    parser.add_argument('--coarse-bundle',type=Path)
    parser.add_argument('--accuracy-only',action='store_true',
                        help='Render the ceramic final accuracy violin without timing')
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    render(args.bundle.resolve(),args.output.resolve(),example=args.example,
           coarse_bundle=None if args.coarse_bundle is None else args.coarse_bundle.resolve(),
           accuracy_only=args.accuracy_only)
