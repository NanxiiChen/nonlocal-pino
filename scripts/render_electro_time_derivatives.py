"""Render only the completed five-arm temporal study; never run inference.

Run with the established PDF audit dependencies:
PYTHONPATH=/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_electro_time_derivatives
    --bundle BUNDLE --output NEW_DIRECTORY
"""
import argparse
import csv
import json
from pathlib import Path
import platform

import numpy as np


ARMS = ('jvp', 'bdf50', 'bdf100', 'bdf150', 'bdf200')
COLORS = dict(jvp='#E64B35', bdf2='#4DBBD5')


def read(path):
    return json.loads(Path(path).read_text())


def load(bundle):
    journal = read(bundle/'journal.json')
    if journal['status'] != 'complete':
        raise ValueError('All five formal trainings and final audits must complete before plotting')
    stages = journal['stages']
    expected = ['train-probe-bdf200'] + [n+'-'+arm for arm in ARMS for n in ('train', 'audit')]
    if ([s['name'] for s in stages] != expected
            or any(s['status'] != 'passed' or s['exit_code'] != 0 for s in stages)
            or journal['iterations'] != 15000 or journal['concurrent_training']):
        raise ValueError('Require the declared serial cold15k study including all final audits')
    result = read(bundle/'results.json')
    if (result['status'] != 'passed' or result['gpu'] != journal['gpu']
            or [r['arm'] for r in result['results']] != list(ARMS)):
        raise ValueError('Final report does not match the completed owner')
    cohort, normalized, shared_source = None, None, None
    for arm, item in zip(ARMS, result['results'], strict=True):
        run = Path(item['run'])
        if str(run) != journal['runs'][arm] or item['steps'] != 15000:
            raise ValueError('Unexpected final checkpoint or update budget')
        report = read(run/'time_derivative_audit.json')
        for key in ('mean', 'channel_means', 'channel_errors', 'sample_std', 'time_derivative'):
            if item[key] != report[key]:
                raise ValueError('Results/audit mismatch: '+arm+'/'+key)
        e = np.asarray(item['channel_errors'], dtype=float)
        if (item['status'] != 'passed' or item['sample_count'] != 64
                or e.shape != (64,2) or not np.isfinite(e).all() or np.any(e < 0)
                or not item['identical_initialization_and_spatial_condition_draws']
                or not item['canonical_time_draw_replay_passed']):
            raise ValueError('Incomplete final64case physical-channel evidence')
        np.testing.assert_allclose(e.mean(0), item['channel_means'], rtol=0, atol=1e-14)
        np.testing.assert_allclose([e.mean(), e.mean(1).std(ddof=1)],
                                  [item['mean'], item['sample_std']], rtol=0, atol=1e-14)
        training = next(s for s in stages if s['name'] == 'train-'+arm)
        if item['cold_process_seconds'] != training['seconds'] or training['seconds'] <= 0:
            raise ValueError('Require actual complete cold-process time')
        config = read(run/'config.json')
        derivative = config.pop('time_discretization') if 'time_discretization' in config else dict(kind='jvp')
        expected_derivative = dict(kind='jvp') if arm=='jvp' else dict(
            kind='bdf2', intervals=int(arm[3:]), startup='backward_euler', sampling='uniform_nodes')
        if derivative != expected_derivative or item['time_derivative'] != expected_derivative:
            raise ValueError('Unexpected temporal discretization')
        config['log'].pop('run_name')
        monitor = read(run/'local_monitor.json')
        source = sorted(str(f.relative_to(run/'source')) for f in (run/'source').rglob('*.py'))
        if cohort is None:
            cohort, normalized, shared_source = monitor, config, source
        elif monitor != cohort or config != normalized or source != shared_source:
            raise ValueError('Different test cohort, spatial/physical recipe or numerical source list')
        if arm != 'jvp':
            baseline = Path(journal['runs']['jvp'])
            for name in source:
                if (run/'source'/name).read_bytes() != (baseline/'source'/name).read_bytes():
                    raise ValueError('Saved numerical source differs: '+name)
        timing = read(run/'timing.json')
        memory = read(run/'memory.json')
        item['resources'] = dict(
            first_update_compile_and_call_seconds=timing['first_update_compile_and_call_seconds'],
            warm_nonrefresh_median_seconds=timing['warm_nonrefresh_median_seconds'],
            warm_refresh_median_seconds=timing['warm_refresh_median_seconds'],
            active_peak_gib=max(r['allocator_stats']['peak_bytes_in_use'] for r in memory)/2**30,
            timing=str(run/'timing.json'), memory=str(run/'memory.json'))
    if cohort['indices'] != list(range(64)) or len(cohort['times']) != 21:
        raise ValueError('Require the full declared64case/21time cohort')
    return result, journal, cohort


def render_records(result, journal, cohort, output, *, example, source_bundles, reproduction):
    """Draw already qualified case-specific endpoints with the shared paper style."""
    references = dict(electropolish2d='local-FD', icemelting3d='native nonlocal-graph',
                      particle_corrosion2d='local-FEM')
    if example not in references:
        raise ValueError('Unsupported temporal comparison example: '+example)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.text import Text
    from fontTools.ttLib import TTFont
    import fitz
    from docs.tasks.ceramic_fem_comparison_figures import FONT, style

    output.mkdir(parents=True, exist_ok=False)
    table = output/(example+'_time_derivatives.csv')
    with table.open('w',newline='') as stream:
        writer = csv.writer(stream)
        channels = ['phi_mean','c_mean'] if example in ('electropolish2d','particle_corrosion2d') else ['phi_mean']
        writer.writerow(['method','time_intervals','delta_t_star',*channels,
                         'channel_mean','sample_sd','complete_cold_seconds','active_peak_gib'])
        for item in result['results']:
            count = '' if item['arm']=='jvp' else item['time_derivative']['intervals']
            writer.writerow(['JVP' if item['arm']=='jvp' else 'BDF2',count,
                '' if count=='' else 1/count,*item['channel_means'],item['mean'],
                item['sample_std'],item['cold_process_seconds'],item['resources']['active_peak_gib']])
    jvp, *fd = result['results']
    n = np.array([r['time_derivative']['intervals'] for r in fd])
    mean = np.array([r['mean'] for r in fd])
    sd = np.array([r['sample_std'] for r in fd])
    cost = np.array([r['cold_process_seconds'] for r in fd])
    size = [170,64]
    base = output/(example+'_time_derivatives')
    with matplotlib.rc_context(style()):
        fig, axes = plt.subplots(1,2,figsize=np.asarray(size)/25.4)
        fig.subplots_adjust(left=.105, right=.985, bottom=.22, top=.93, wspace=.43)
        for ax in axes:
            ax.set_xticks(n)
            ax.set_xlabel('Time intervals')
            ax.spines[['top','right']].set_visible(False)
        axes[0].plot(n,mean,'o-',color=COLORS['bdf2'],lw=1.05,ms=3.5,
                     mec='white',mew=.65,label='BDF2')
        axes[0].fill_between(n,mean-sd,mean+sd,color=COLORS['bdf2'],alpha=.18,lw=0)
        axes[0].axhline(jvp['mean'],color=COLORS['jvp'],lw=1.05,label='JVP')
        axes[0].axhspan(jvp['mean']-jvp['sample_std'],jvp['mean']+jvp['sample_std'],
                       color=COLORS['jvp'],alpha=.13,lw=0)
        axes[0].set_ylabel('Rel. L² error')
        axes[0].legend(loc='best',handlelength=2)
        axes[1].plot(n,cost,'o-',color=COLORS['bdf2'],lw=1.05,ms=3.5,mec='white',mew=.65)
        axes[1].axhline(jvp['cold_process_seconds'],color=COLORS['jvp'],lw=1.05)
        axes[1].set_ylabel('Cold training time (s)')
        for ax,label in zip(axes,('(a)','(b)'),strict=True):
            ax.text(-.22,1.025,label,transform=ax.transAxes,fontsize=7)
        fig.canvas.draw()
        for text in fig.findobj(Text):
            if text.get_visible() and text.get_text():
                text.set_fontproperties(FontProperties(fname=str(FONT),size=text.get_fontsize()))
                text.set_color('#222222')
        limits = [list(ax.get_ylim()) for ax in axes]
        if not all(ax.get_autoscaley_on() for ax in axes):
            raise ValueError('Automatic y limits are required')
        fig.savefig(base.with_suffix('.pdf'),metadata={'CreationDate':None,'ModDate':None})
        fig.savefig(base.with_suffix('.png'),dpi=300)
        plt.close(fig)
    with fitz.open(base.with_suffix('.pdf')) as doc:
        page = doc[0]
        np.testing.assert_allclose([page.rect.width,page.rect.height],np.asarray(size)*72/25.4,atol=1e-4)
        spans = [s for b in page.get_text('dict')['blocks'] if b['type']==0
                 for line in b['lines'] for s in line['spans']]
        if not spans or page.get_images() or any(not 4.99<=s['size']<=7.01 for s in spans):
            raise ValueError('Require editable5--7pt text and vector statistical fields')
        if any(not page.rect.contains(fitz.Rect(s['bbox'])) for s in spans):
            raise ValueError('Clipped PDF text')
        fonts = page.get_fonts(full=True)
        for font in fonts:
            if font[2] not in ('TrueType','Type0') or not doc.extract_font(font[0])[3]:
                raise ValueError('Require embedded TrueType text')
        with fitz.open(stream=doc.tobytes(),filetype='pdf') as edit:
            for label, replacement, y in [('Rel. L² error','Rel. L² score',8),('BDF2','FD',16)]:
                matches = edit[0].search_for(label)
                if not matches:
                    raise ValueError('Missing editable label: '+label)
                edit[0].add_redact_annot(matches[0],fill=(1,1,1))
                edit[0].apply_redactions(images=0,graphics=0)
                edit[0].insert_text((5,y),replacement,fontsize=7,fontname='plot_helvetica',fontfile=str(FONT))
            if 'L² score' not in edit[0].get_text() or 'FD' not in edit[0].get_text():
                raise ValueError('Temporary-copy text edit failed')
    with TTFont(FONT) as font:
        font_family = font['name'].getDebugName(1)
    steps = result['results'][0]['steps']
    endpoints = journal['sampled_endpoints_per_update']
    reference = references[example]
    caption = (f'Final{steps}update weights,64shared {reference} test inputs. Equal-point physical-channel '
        'space-time relativeL2 then channel/sample mean. Shading is one across-case sampleSD, not '
        f'a confidence interval. BDF2 uses{endpoints}fresh endpoint collocations per update on each declared '
        f'uniform grid; JVP retains{endpoints}continuous-time draws and has no fixed interval count. '
        'Complete cold process time includes setup, compilation, all training/evaluations, writes '
        'and exit; offline references, the separate resource probe and post-training audits are excluded.')
    provenance = dict(status='passed',example=example,source_bundles=[str(p) for p in source_bundles],
        data=[str(p/'results.json') for p in source_bundles],
        journals=[str(p/'journal.json') for p in source_bundles],csv=str(table),pdf=str(base.with_suffix('.pdf')),png=str(base.with_suffix('.png')),
        size_mm=size,font=str(FONT),font_family=font_family,math_font='DejaVu Sans (no math glyphs used)',
        colors=COLORS,automatic_y_limits=limits,uncertainty='One across64case sampleSD, ddof=1',
        caption=caption,source_cohort=cohort,results=result['results'],gpu=journal['gpu'],
        versions=dict(python=platform.python_version(),matplotlib=matplotlib.__version__,numpy=np.__version__),
        pdf_fonts=[list(f) for f in fonts],
        text_edit_probe='Programmatic temporary-copy label edits passed; no GUI editor claim',
        reproduction=reproduction)
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='passed',pdf=provenance['pdf'],png=provenance['png'])))


def render(bundle, output):
    result, journal, cohort = load(bundle)
    render_records(result, journal, cohort, output, example='electropolish2d',
        source_bundles=[bundle], reproduction=(
            'PYTHONPATH=/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_electro_time_derivatives '
            f'--bundle {bundle} --output NEW_DIRECTORY'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    render(args.bundle.resolve(),args.output.resolve())
