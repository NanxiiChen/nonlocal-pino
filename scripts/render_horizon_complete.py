"""Render the complete Case II horizon sensitivity study from 18 final evaluations.

From the project root, after the four final evaluations, run
.venv/bin/python docs/tasks/electro_horizon_complete_audit.py --root STUDY
PYTHONPATH=/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_horizon_complete \
    --root STUDY --output DIR
"""

import argparse
import copy
import csv
import json
from pathlib import Path
import subprocess

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import scipy

from docs.tasks.ceramic_fem_comparison_figures import (
    FONT, PDFFONTS, log_axis, plt, read, save, style,
)
from scripts.pino_comparison_plot import draw_log_violin
from scripts.render_electropolish_horizon_supplement import FINE, TABLES, load_scores


SIZE_MM = [165.1, 51]
INVERSE_H = (100, 150, 200)
FIXED_H = tuple((200, r) for r in FINE)
FIXED_DELTA = ((100, 1.5), (150, 2.25), (200, 3))
ADDITIONS = {(n, r): f'n{n + 1}-ratio{int(100*r)}'
             for n in (100, 150) for r in (1.75, 2.25)}


def controls(config):
    """Compare everything except the grid, radius, halo capacity and paths."""
    c = copy.deepcopy(config)
    del c['sample']['Nx'], c['sample']['Ny'], c['nl']['delta']
    del c['sample']['spatial']['max_nodes'], c['sample']['spatial']['max_edges']
    del c['log']['log_dir'], c['log']['run_name']
    return c


def channel_errors(records):
    """Reconstruct the two per-profile relative L2 errors from the saved norms."""
    num = np.array([v['numerator_squared'] for v in records])
    den = np.array([v['denominator_squared'] for v in records])
    if (num.shape != (len(records), 2) or den.shape != num.shape or np.any(num < 0)
            or np.any(den <= 0) or not np.isfinite(num).all() or not np.isfinite(den).all()):
        raise ValueError('Invalid squared field norms')
    errors = np.sqrt(num/den)
    np.testing.assert_allclose(errors, [[v['phi'], v['c']] for v in records], rtol=1e-12)
    np.testing.assert_allclose(errors.mean(axis=1), [v['channel_mean'] for v in records], rtol=1e-12)
    return errors


def evaluate(run, key, reference, baseline):
    config = read(run / 'config.json')
    ev = read(run / 'evaluation64.json')
    n, r = key
    if (config['sample']['Nx'] != n + 1 or config['sample']['Ny'] != n//2 + 1
            or not np.isclose(n*config['nl']['delta'], r, rtol=0, atol=1e-12)
            or config['nl']['kernel'] != 'cubic' or config['train']['seed'] != 42
            or config['train']['iterations'] != 10000 or controls(config) != baseline):
        raise ValueError(f'Unexpected training configuration at {run}')
    checkpoint = (run / 'model_final.eqx').resolve(strict=True)
    records = ev['records']
    if (Path(ev['run']).resolve() != run or Path(ev['checkpoint']).resolve() != checkpoint
            or ev['steps'] != 10000 or ev['count'] != 64 or ev['ddof'] != 1
            or ev['time_indices'] != reference['time_indices'] or ev['metric'] != reference['metric']
            or [[v['index'], v['surface_id'], v['reference']] for v in records] != reference['references']):
        raise ValueError(f'Expected the paired final FD101 evaluation at {run}')

    fields = channel_errors(records)
    scores = fields.mean(axis=1)
    for channel, values in [('phi', fields[:, 0]), ('c', fields[:, 1]), ('channel_mean', scores)]:
        stats = ev['statistics'][channel]
        np.testing.assert_allclose([values.mean(), values.std(ddof=1)],
                                   [stats['mean'], stats['std']], rtol=1e-12)
    subset = [v for v in records if 'refinement' in v]
    if [v['index'] for v in subset] != [0, 21, 42, 63]:
        raise ValueError(f'Unexpected refined FD profiles at {run}')
    info = dict(inverse_h=n, ratio=r, delta=config['nl']['delta'], mean=scores.mean(),
                median=np.median(scores), sd=scores.std(ddof=1), phi=fields[:, 0].mean(),
                c=fields[:, 1].mean(), fd101_subset=scores[[0, 21, 42, 63]].mean(),
                config=str(run/'config.json'), checkpoint=str(checkpoint),
                evaluation=str(run/'evaluation64.json'))
    for size in ('201', '401'):
        info[f'fd{size}_subset'] = channel_errors([v['refinement'][size] for v in subset]).mean()
    samples = [dict(inverse_h=n, ratio=r, delta=info['delta'], index=v['index'],
                    surface_id=v['surface_id'], phi=phi, c=c, channel_mean=score)
               for v, (phi, c), score in zip(records, fields, scores, strict=True)]
    return scores, info, samples


def collect(root):
    audit = read(root / 'audit.json')
    if audit['status'] != 'passed' or set(audit['records']) != set(ADDITIONS.values()):
        raise ValueError('Expected a successful independent audit of the four new runs')
    archived, sources, reference = load_scores()
    runs = {(read(s['config'])['sample']['Nx'] - 1, round(s['ratio'], 8)):
            Path(s['evaluation']).resolve().parent for s in sources}
    expected = {(n, r) for n in INVERSE_H for r in FINE}
    if set(runs) != expected - ADDITIONS.keys() or len(sources) != 14:
        raise ValueError('Expected the 14 archived grid and ratio pairs')
    runs.update({key: root/'runs'/name for key, name in ADDITIONS.items()})
    baseline = controls(read(runs[100, 2]/'config.json'))
    rows, summary, samples = {}, [], []
    for key, run in sorted(runs.items()):
        values, info, records = evaluate(run, key, reference, baseline)
        if key in ADDITIONS:
            checked = audit['records'][ADDITIONS[key]]
            if checked['evaluation'] != info['evaluation']:
                raise ValueError(f'Audit belongs to a different run at {key}')
            np.testing.assert_allclose(values, checked['scores'], rtol=1e-12)
        else:
            n, r = key
            np.testing.assert_allclose(values, archived[n + 1, r], rtol=1e-12)
        rows[key] = values
        summary.append(info)
        samples.extend(records)
    np.testing.assert_allclose([r/n for n, r in FIXED_DELTA], .015, atol=1e-14, rtol=0)
    return rows, summary, samples, reference


def paired_summary(rows):
    """Count within-profile changes on the same 64 inputs, separately for each setting."""
    minima = {}
    for n in INVERSE_H:
        values = np.stack([rows[n, r] for r in FINE])
        lowest = values == values.min(axis=0)
        minima[str(n)] = dict(ratios=FINE, lowest_counts=lowest.sum(axis=1).tolist(),
                              tied_profiles=int((lowest.sum(axis=0) > 1).sum()))
    changes = []
    for r in FINE:
        difference = rows[200, r] - rows[100, r]
        changes.append(dict(ratio=r, mean_change=difference.mean(),
                            improved=int((difference < 0).sum()),
                            worsened=int((difference > 0).sum())))
    coarse, middle, fine = (rows[key] for key in FIXED_DELTA)
    fixed = dict(delta=.015, improved_overall=int((fine < coarse).sum()),
                 improved_both_steps=int(((fine < middle) & (middle < coarse)).sum()))
    return dict(minima_by_inverse_h=minima, fine_minus_coarse=changes, fixed_delta=fixed)


def blend(first, second, weight):
    a, b = map(mpl.colors.to_rgb, (first, second))
    return mpl.colors.to_hex((1-weight)*np.array(a) + weight*np.array(b))


def color_scale(rows):
    # Preserve the selected scale. If necessary extend a bound to the next 0.005.
    means = np.array([v.mean() for v in rows.values()])
    low = min(.015, np.floor(means.min()*200)/200)
    high = max(.055, np.ceil(means.max()*200)/200)
    anchors = [(0., '#3C5488'), (.06, blend('#3C5488', '#4DBBD5', .72)),
               (.21, blend('#00A087', '#91D1C2', .43)), (.34, '#91D1C2'),
               (.5, '#FAFAFA'), (.75, '#F39B7F'), (1., '#E64B35')]
    cmap = mpl.colors.LinearSegmentedColormap.from_list('blue-green', anchors, N=129)
    norm = mpl.colors.Normalize(vmin=low, vmax=high)
    spec = dict(palette=cmap.name, anchors=anchors, limits=[low, high], pivot=(low+high)/2,
                normalization='Linear in the mean error', interpolation='linear sRGB', levels=cmap.N)
    return mpl.cm.ScalarMappable(norm, cmap), spec


def matrix(ax, cax, rows, scale):
    ax.set_title('(a)   Mean error by grid and horizon', loc='left', pad=7)
    ax.set_xticks(range(len(FINE)), [f'{r:g}' for r in FINE])
    ax.set_yticks([2, 1, 0], [f'1/{n}' for n in INVERSE_H])
    ax.set_xlabel(r'Horizon ratio  $\delta/h$', labelpad=3)
    ax.set_ylabel(r'Grid spacing  $h$', labelpad=3)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=3)
    ax.margins(0)
    for (n, r), values in rows.items():
        x, y = FINE.index(r), 2-INVERSE_H.index(n)
        mean = values.mean()
        ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, edgecolor='white', lw=1,
                               facecolor=scale.to_rgba(mean)))
        ax.text(x, y, f'{mean:.4f}', ha='center', va='center', size=6)

    # Overlap the vector strips slightly to suppress seams in PDF viewers.
    steps = scale.cmap.N
    for i in range(steps):
        cax.add_patch(Rectangle((0, i/steps), 1, (1.4 if i+1 < steps else 1)/steps,
                                facecolor=scale.cmap(i), edgecolor='none'))
    cax.margins(0)
    cax.spines[:].set_linewidth(.35)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    lo, hi = scale.get_clim()
    ticks = [i/200 for i in range(round(lo*200), round(hi*200)+1)
             if i % 2 == 0 or i in (round(lo*200), round(hi*200))]
    cax.set_yticks(scale.norm(ticks), [f'{v:g}' for v in ticks])
    cax.tick_params(length=1.8, width=.4, pad=2, labelsize=5.5)


def distributions(ax, rows, keys, labels, xlabel, title, scale):
    ax.set_title(title, loc='left', pad=7)
    ax.set_xlabel(xlabel, labelpad=3)
    ax.set_xticks(range(len(keys)), labels)
    ax.set_xlim(-.52, len(keys)-.48)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.margins(y=.055)
    log_axis(ax)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y', color='#dedede', lw=.4)
    ax.tick_params(length=2, pad=2.8)
    stats = []
    for pos, (n, r) in enumerate(keys):
        values = rows[n, r]
        color = scale.to_rgba(values.mean())
        density = draw_log_violin(ax, values, pos, color, peak_half_width=.305)
        ax.collections[-1].set_alpha(1)
        stats.append(dict(inverse_h=n, ratio=r, position=pos, color=color, **density))
    return stats


def render(rows, output):
    fig = plt.figure(figsize=np.array(SIZE_MM)/25.4)

    def axes(x, width, **kwargs):
        return fig.add_axes([x/SIZE_MM[0], .208, width/SIZE_MM[0], .654], **kwargs)

    a = axes(11.6, 54.6)
    b = axes(90.5, 43.6)
    c = axes(139.6, 21.8, sharey=b)
    scale, spec = color_scale(rows)
    matrix(a, axes(68.2, 2), rows, scale)
    b.set_ylabel('Rel. L² error', labelpad=4)
    violins = distributions(b, rows, FIXED_H, [f'{r:g}' for r in FINE],
                            r'Horizon ratio  $\delta/h$', r'(b)   Fixed spacing  $h=1/200$', scale)
    violins += distributions(c, rows, FIXED_DELTA, [f'1/{n}' for n, _ in FIXED_DELTA],
                             r'Grid spacing  $h$', r'(c)   Fixed $\delta=0.015$', scale)
    c.tick_params(labelleft=False)
    figure = save(fig, output/'case_ii_sensitivity', SIZE_MM,
                  edit_label=('Mean error by grid and horizon', 'Mean error by grid'))
    text = subprocess.check_output([str(PDFFONTS.with_name('pdftotext')), figure['pdf'], '-'],
                                   text=True)
    if any(label not in text for label in ['Mean error by grid and horizon', 'Fixed spacing',
                                            '0.015', '1/150', '1.75', '2.25']):
        raise ValueError('Missing grid or ratio labels in the PDF')
    return figure, violins, spec


def write_table(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main(root, output):
    rows, summary, samples, reference = collect(root)
    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(style()):
        figure, violins, scale = render(rows, output)
    write_table(output/'sensitivity.csv', summary)
    write_table(output/'scores.csv', samples)
    fonts = [str(FONT), *(font_manager.findfont(font_manager.FontProperties(
        family='DejaVu Sans', style=s), fallback_to_default=False) for s in ['normal', 'oblique'])]
    receipt = dict(source=str(Path(__file__).resolve()), root=str(root), tables=list(map(str, TABLES)),
                   seed=42, updates=10000, runs=summary, evaluation=reference, channels=['phi', 'c'],
                   audit=str(root/'audit.json'), paired=paired_summary(rows),
                   reference='Local FD101 on 101 × 51 points', times=np.linspace(0, 1, 21).tolist(),
                   fixed_h=FIXED_H, fixed_delta=FIXED_DELTA, matrix_scale=scale, fonts=fonts,
                   numpy=np.__version__, matplotlib=mpl.__version__, scipy=scipy.__version__,
                   figure=figure, violins=violins, kde='log10 Gaussian, Scott, three bandwidths, '
                   'equal peak width, sample quartiles')
    (output/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    main(args.root.resolve(strict=True), args.output.resolve())
