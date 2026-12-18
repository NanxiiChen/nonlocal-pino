"""Render the Case II horizon supplement from the two archived score tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullLocator
import numpy as np
import scipy

from docs.tasks.ceramic_fem_comparison_figures import FONT, ROOT, log_axis, read, save, style
from scripts.pino_comparison_plot import draw_log_violin


TABLES = [ROOT / 'artifacts' / f'electropolish_cost_error{tag}_validation.json'
          for tag in ('_three_curves', '')]
GRIDS = [(101, 51, '#E64B35', 'o'), (151, 76, '#4DBBD5', 's'), (201, 101, '#00A087', '^')]
SHARED = (1.5, 2, 2.5, 3)
FINE = (1.5, 1.75, 2, 2.25, 2.5, 3)
REFERENCE = 2
SIZE_MM = [165.1, 53]  # 468 PDF points of text width in main.pdf


def load_scores():
    common, full = map(read, TABLES)
    evaluation = common['evaluation']
    refs = evaluation['references']
    if (evaluation != full['evaluation'] or [r[0] for r in refs] != list(range(64))
            or len({r[1] for r in refs}) != 64 or evaluation['time_indices'] != [0, *range(5, 25)]):
        raise ValueError('Expected the same 64 ordered FD101 profiles and 21 evaluation frames')
    scores, sources = {}, []
    for table, grids, ratios in ((common, GRIDS, SHARED), (full, GRIDS[-1:], FINE)):
        for nx, ny, _, _ in grids:
            for ratio in ratios:
                row, = [r for r in table['rows'] if r['particles'] == nx*ny
                        and abs(r['ratio'] - ratio) < 1e-12]
                key = nx, ratio
                channels = np.asarray(row['channels'])
                if (channels.shape != (64, 2) or not np.isfinite(channels).all()
                        or np.any(channels < 0) or abs(row['delta']*(nx-1) - ratio) > 1e-12):
                    raise ValueError(f'Invalid channels or horizon for {key}')
                values = channels.mean(axis=1)
                np.testing.assert_allclose(values, row['scores'], rtol=1e-12, atol=0)
                np.testing.assert_allclose(values.mean(), row['mean'], rtol=1e-12, atol=0)
                if key in scores:
                    np.testing.assert_array_equal(scores[key], values)
                    continue
                scores[key] = values
                sources.append({k: row[k] for k in ('config', 'checkpoint', 'evaluation',
                                                     'particles', 'delta', 'ratio', 'mean')})
    return scores, sources, evaluation


def swarm_offsets(x_pt):
    """Pack equal-size dots vertically in points while preserving every x value."""
    gap = 1.83
    offsets = np.zeros(len(x_pt))
    placed = []
    for i in np.argsort(x_pt, kind='stable'):
        near = [j for j in placed if x_pt[i] - x_pt[j] < gap]
        dx = x_pt[i] - x_pt[near]
        dy = np.sqrt(gap**2 - dx**2)
        choices = np.r_[0., offsets[near] - dy, offsets[near] + dy]
        valid = np.all(dx**2 + (choices[:, None] - offsets[near])**2 >= gap**2 - 1e-9, axis=1)
        options = choices[valid]
        offsets[i] = options[np.argmin(abs(options))]
        placed.append(i)
    return offsets


def fine_grid_violins(ax, scores):
    """Show the six empirical error distributions at their actual horizon ratios."""
    nx, ny, color, _ = GRIDS[-1]
    ax.set_title(f'(b)   Error distributions on the {nx} × {ny} grid', loc='left', pad=7)
    ax.set_xlabel(r'Horizon ratio  $r=\delta/h$', labelpad=3)
    ax.set_ylabel('Rel. L² error', labelpad=4)
    ax.set_xticks(FINE, [f'{r:g}' for r in FINE])
    log_axis(ax)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y', color='#dedede', lw=.4)
    ax.margins(x=.045, y=.06)
    width = .09
    violins = []
    for ratio in FINE:
        stats = draw_log_violin(ax, scores[nx, ratio], ratio, color, peak_half_width=width)
        violins.append(dict(ratio=ratio, **stats))
    return dict(color=color, peak_half_width=width, distributions=violins,
                density='Gaussian KDE in log10 error, Scott bandwidth, three-bandwidth tails',
                dashes='Sample quartiles at 25%, 50% and 75%')


def draw(output, scores, *, violins):
    fig = plt.figure(figsize=np.array(SIZE_MM)/25.4)
    left = fig.add_axes([.073, .204, .336, .670])
    right = fig.add_axes([.582, .204, .401, .670] if violins else [.556, .204, .345, .670])
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=2.3, pad=2.2)
        ax.set_axisbelow(True)
    left.set_title('(a)   Mean error by training grid', loc='left', pad=7)
    left.set_xlabel(r'Horizon ratio  $r=\delta/h$', labelpad=3)
    left.set_ylabel('Rel. L² error', labelpad=4)
    left.set_xticks(SHARED, [f'{r:g}' for r in SHARED])
    left.set_yticks([.02, .03, .04, .05])
    left.margins(x=.045, y=.105)
    left.grid(axis='y', color='#dedede', lw=.4)
    for nx, ny, color, marker in GRIDS:
        y = [scores[nx, r].mean() for r in SHARED]
        left.plot(SHARED, y, color=color, marker=marker, ms=3.8, lw=1, mec='white', mew=.45)
        left.annotate(f'{nx} × {ny}', (SHARED[-1], y[-1]), xytext=(6, 0),
                      textcoords='offset points', va='center')

    if violins:
        distribution = fine_grid_violins(right, scores)
    else:
        paired_differences(fig, right, scores)
    receipt = save(fig, output/'electropolish_horizon', SIZE_MM,
                   edit_label=('Mean error by training grid', 'Mean error by grid'))
    if violins:
        receipt['violins'] = distribution
    return receipt


def paired_differences(fig, right, scores):
    right.set_title('(b)   Paired differences on the 201 × 101 grid', loc='left', pad=7)
    right.set_xlabel(r'Error difference  $E(r)-E(2)$', labelpad=3)
    right.set_ylabel(r'$r=\delta/h$', labelpad=3)
    right.set_xlim(-.01, .045)
    right.set_xticks([-.01, 0, .01, .02, .03, .04], ['−0.01', '0', '0.01', '0.02', '0.03', '0.04'])
    right.axvline(0, color='#555555', ls=(0, (3, 2)), lw=.65)
    right.tick_params(axis='y', length=0, pad=4)
    right.spines['left'].set_visible(False)
    right.text(1.135, 1.069, r'Lower at $r=2$', transform=right.transAxes,
               ha='center', va='bottom', fontsize=6)
    ratios = [r for r in FINE if r != REFERENCE]
    centers = np.arange(len(ratios))[::-1]
    right.set_yticks(centers, [f'{r:g}' for r in ratios])
    right.margins(y=0)
    right.update_datalim([(0, -.5), (0, len(ratios)-.5)])
    right.autoscale_view()
    width, height = fig.get_size_inches()*72*right.get_position().size
    for i, r in zip(centers, ratios, strict=True):
        delta = scores[201, r] - scores[201, REFERENCE]
        if delta.min() <= right.get_xlim()[0] or delta.max() >= right.get_xlim()[1]:
            raise ValueError(f'Paired differences exceed the plot limits for {r}')
        offsets = swarm_offsets(delta*width/np.ptp(right.get_xlim()))*len(ratios)/height
        if abs(offsets).max() > .43:
            raise ValueError(f'Insufficient room for the {r} swarm')
        right.scatter(delta, i+offsets, s=1.55**2, color=GRIDS[-1][2], linewidths=0)
        median = np.median(delta)
        right.plot([median, median], [i-.29, i+.29], lw=.9, color='#222222')
        right.text(1.135, i, f'{np.count_nonzero(delta > 0)}/64',
                   transform=right.get_yaxis_transform(), ha='center', va='center')


def render(output, *, violins):
    output.mkdir(exist_ok=True, parents=True)
    scores, sources, evaluation = load_scores()
    fine = np.array([scores[201, r] for r in FINE])
    wins = (fine == fine.min(axis=0)).sum(axis=1)
    if wins.sum() != 64:
        raise ValueError('Ties require explicit reporting')
    with (output/'profiles.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['nx', 'ny', 'delta_over_h', 'index', 'surface_id', 'error', 'error_minus_r2'])
        for (nx, r), values in scores.items():
            for (i, surface, _), value in zip(evaluation['references'], values, strict=True):
                writer.writerow([nx, (nx+1)//2, r, i, surface, value, value-scores[nx, REFERENCE][i]])
    with matplotlib.rc_context(style()):
        receipt = draw(output, scores, violins=violins)
        fonts = [str(FONT), *(font_manager.findfont(font_manager.FontProperties(
            family='DejaVu Sans', style=s), fallback_to_default=False) for s in ['normal', 'oblique'])]
    meta = dict(inputs=list(map(str, TABLES)), sources=sources, evaluation=evaluation, seed=42,
                updates=10000, reference='Local FD101, 101 × 51', times=np.linspace(0, 1, 21).tolist(),
                channels=['phi', 'c'], panels=['means at shared ratios',
                    'fine-grid error distributions' if violins else 'fine-grid paired differences'],
                display='Straight segments join measured means. ' + (
                    'Equal peak widths and dashed sample quartiles.' if violins else
                    'Vertical dot offsets only. Bars mark medians.'),
                grids=GRIDS, shared=SHARED, fine=FINE, fine_minimum_counts=wins.tolist(),
                baseline=REFERENCE, fonts=fonts, matplotlib=matplotlib.__version__,
                numpy=np.__version__, scipy=scipy.__version__, figure=receipt)
    (output/'provenance.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--violins', action='store_true',
                        help='Show fine-grid error distributions in panel (b).')
    args = parser.parse_args()
    render(args.output.resolve(), violins=args.violins)
