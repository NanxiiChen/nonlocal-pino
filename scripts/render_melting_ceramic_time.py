"""Plot the paired ice and ceramic full-grid time studies at 170 mm width."""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullLocator
from matplotlib.transforms import ScaledTranslation
import numpy as np
import scipy

from docs.tasks.ceramic_fem_comparison_figures import FONT, read, save, style
from scripts.pino_comparison_plot import draw_log_violin
from scripts.render_melting_pooled_error import refinement_time


ROOT = Path(__file__).resolve().parents[1]
ICE = ROOT / 'artifacts/melting_full_grid_time_figure.json'
CERAMIC = ROOT / 'artifacts/ceramic_full_grid_time_figure.json'
INTERVALS = [16, 32, 64, 128]
LABELS = ['JVP', *(f'BDF2-{n}' for n in INTERVALS)]
COLORS = ['#E64B35'] + ['#4DBBD5'] * 4
SIZE_MM = [170, 111]
COMPACT_MM = [170, 63]


def study(path):
    data = read(path)
    ice = path == ICE
    if ice:
        if (data['times_seconds'] != [0, 1.25, 2.5, 3.75, 5] or data['steps'] != 10000
                or data['fd_scheme'] != 'centered_7_point_reflected_neumann_rk4'):
            raise ValueError('Expected the five-frame local FD ice comparison')
        rows = data['summaries']
    else:
        if (data['physical_times_seconds'] != list(range(0, 351, 35)) or data['updates'] != 20000
                or data['reference_kind'] != 'local_p1_lumped_fem'):
            raise ValueError('Expected the eleven-frame local FEM ceramic comparison')
        rows = data['arms']
    if (data['seed'] != 42 or 'RTX 4090' not in data['gpu']
            or [r['arm'] for r in rows] != ['jvp', *(f'bdf{n}' for n in INTERVALS)]
            or [r['intervals'] for r in rows] != [None, *INTERVALS]):
        raise ValueError(f'Unexpected study conditions in {path}')
    samples = []
    for row in rows:
        if ice:
            cases = [r for r in data['per_case'] if r['arm'] == row['arm']]
            values = np.array([r['pooled'] for r in cases])
            count = row['time_samples_per_update']
        else:
            cases = row['per_case']
            values = np.array([(r['phi'] + r['c']) / 2 for r in cases])
            np.testing.assert_allclose(values, [r['overall'] for r in cases], rtol=1e-12, atol=0)
            count = row['time_residuals_per_update']
        ids = list(range(2, 66)) if ice else list(range(64))
        expected_times = row['intervals'] if row['arm'] != 'jvp' else (8 if ice else 32)
        if [r['case'] for r in cases] != ids or count != expected_times:
            raise ValueError(f'Incomplete cohort or time grid in {path}, {row["arm"]}')
        mean = row['mean_pooled'] if ice else row['mean']
        np.testing.assert_allclose(values.mean(), mean, rtol=1e-12, atol=0)
        samples.append(values)
    minutes = np.array([r['cold_seconds'] for r in rows]) / 60
    if not np.isfinite(minutes).all() or np.any(minutes <= 0):
        raise ValueError(f'Invalid process clocks in {path}')
    return np.stack(samples), minutes


def distribution(ax, samples, positions, peak_half_width):
    tails = []
    for x, values, color in zip(positions, samples, COLORS, strict=True):
        violin = draw_log_violin(ax, values, x, color, peak_half_width=peak_half_width)
        tails.append(10 ** np.array(violin['support_log10'])[[0, -1]])
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    ax.grid(axis='y', color='#dedede', linewidth=.4)
    ax.set_ylabel('Space-time rel. L² error')
    return tails


def cost_panel(ax, path, samples, minutes, *, log_time=False):
    """Center each distribution at its measured cold time, labeled in minutes."""
    ice = path == ICE
    positions = np.log10(minutes) if log_time else minutes
    span = np.ptp(positions)
    half_width = span * (.030 if ice and not log_time else .041)
    limits = np.array([positions.min() - .155 * span, positions.max() + .128 * span])
    if log_time:
        ax.set_xscale('log')
        ax.xaxis.set_minor_locator(NullLocator())
        limits = 10**limits
    ax.set_xlim(limits)
    ax.margins(y=.12)
    tails = distribution(ax, samples, minutes, half_width)
    ax.tick_params(length=2.6, pad=3)
    ticks = ax.set_xticks(minutes, [f'{t:.2f}' for t in minutes])
    if ice:
        ax.set_ylabel('Rel. L² error')
        # Only the printed labels move. The two ticks are 19 seconds apart.
        shift_pt = 3. if log_time else 4.6
        for tick, dx in zip(ticks[:2], (-shift_pt, shift_pt), strict=True):
            text = tick.label1
            shift = ScaledTranslation(dx / 72, 0, ax.figure.dpi_scale_trans)
            text.set_transform(text.get_transform() + shift)
        offsets = [(-9 if log_time else -8, 0)] + [(0, 4)] * 4
    else:
        ax.set_ylabel('')
        ax.yaxis.set_major_locator(FixedLocator([.03, .05, .1, .2, .3]))
        offsets = [(0, 4)] * 5 if log_time else [(-3, 4), (-3, 4), (3, 4), (6, 4), (0, 4)]
    ax.set_xlabel('Wall time (min)', labelpad=3.6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    floor = ax.get_ylim()[0]
    for x, (low, high), name, offset in zip(minutes, tails, LABELS, offsets, strict=True):
        ax.add_artist(Line2D([x, x], [low, floor], color='#bfbfbf', lw=.5, dashes=(1, 2), zorder=.3))
        beside = ice and name == 'JVP'
        ax.annotate(name, (x, np.median(samples[0]) if beside else high), xytext=offset, textcoords='offset points',
                    ha='right' if beside else 'center', va='center' if beside else 'bottom',
                    fontsize=5.8, bbox=dict(facecolor='white', edgecolor='none', pad=.4))


def render(output, *, integrated=False, log_time=False):
    studies = [
        (ICE, '(a)   Ice melting', 'Phase vs. FD  ·  5 frames', '(b)   10,000 updates'),
        (CERAMIC, '(c)   Ceramic corrosion', 'Phase and concentration vs. FEM  ·  11 frames',
         '(d)   20,000 updates'),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    size = COMPACT_MM if integrated else SIZE_MM
    with plt.rc_context(style()):
        if integrated:
            fig, axes = plt.subplots(1, 2, figsize=np.array(size) / 25.4)
            fig.subplots_adjust(left=.094, right=.986, bottom=.176, top=.855, wspace=.19)
        else:
            fig, axes = plt.subplots(2, 2, figsize=np.array(size) / 25.4,
                                     gridspec_kw={'width_ratios': [1.09, 1]})
            fig.subplots_adjust(left=.098, right=.985, top=.922, bottom=.094, wspace=.28, hspace=.47)
        for panel, (path, title, reference, budget) in zip(axes, studies, strict=True):
            samples, minutes = study(path)
            records.append(dict(source=str(path.relative_to(ROOT)), means=samples.mean(axis=1).tolist(),
                                cold_minutes=minutes.tolist()))
            if integrated:
                cost_panel(panel, path, samples, minutes, log_time=log_time)
                panel.set_title('(a)   Ice melting' if path == ICE else '(b)   Ceramic corrosion',
                                loc='left', pad=8)
                continue
            error, clock = panel
            distribution(error, samples, range(5), .32)
            error.scatter(range(5), samples.mean(axis=1), marker='D', s=10, facecolor='#333333',
                          edgecolor='white', linewidth=.38, zorder=4, label='Mean')
            error.set_xticks(range(5), LABELS)
            error.set_xlim(-.55, 4.55)
            error.set_title(title, loc='left', pad=6)
            error.set_title(reference, loc='right', fontsize=5.7, pad=6)
            refinement_time(clock, INTERVALS, minutes, COLORS)
            clock.set_title(budget, loc='left', pad=6)
            clock.set_title('1 × RTX 4090', loc='right', fontsize=5.7, pad=6)
            if path == CERAMIC:
                error.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
                clock.yaxis.set_major_locator(MaxNLocator(nbins=5))
                # The reference crosses the default label position above BDF2-32.
                for label in clock.texts:
                    if label.xy[0] == 32:
                        label.set_position((0, -5))
                        label.set_verticalalignment('top')
            for label in clock.texts:
                label.set_bbox(dict(facecolor='white', edgecolor='none', pad=.25))
            for ax in (error, clock):
                ax.spines[['top', 'right']].set_visible(False)
                ax.tick_params(axis='x', length=0, pad=4)
                ax.set_axisbelow(True)
        if not integrated:
            axes[0, 1].set_xlabel('')
            axes[0, 0].legend(loc='upper left', borderaxespad=.1, handletextpad=.1)
            axes[1, 0].set_xlabel('Time derivative')
            fig.align_ylabels()
        save(fig, output, size, edit_label=('JVP', 'AD'))
    manifest = dict(studies=records, methods=LABELS, cases_per_method=64,
                    distribution='Gaussian KDE on log10 ratios, Scott bandwidth, 3-bandwidth tails, '
                                 'equal peak widths, dashed quartiles',
                    size_mm=size, font=str(FONT), matplotlib=matplotlib.__version__,
                    numpy=np.__version__, scipy=scipy.__version__,
                    outputs=[str(output.with_suffix(ext)) for ext in ('.pdf', '.png')])
    if integrated:
        scale = 'Logarithmic' if log_time else 'Linear'
        manifest['layout'] = f'{scale} wall time in minutes, log relative L2 error, independent violins'
    else:
        manifest['distribution'] += ', diamonds for arithmetic means'
    output.with_suffix('.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Output path without extension')
    parser.add_argument('--integrated', action='store_true', help='Plot distributions at measured times')
    parser.add_argument('--log-time', action='store_true', help='Space measured minutes logarithmically')
    args = parser.parse_args()
    if args.log_time and not args.integrated:
        parser.error('--log-time requires --integrated')
    render(args.output, integrated=args.integrated, log_time=args.log_time)
