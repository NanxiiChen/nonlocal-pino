"""Plot ice melting five-frame phase errors from the paired local FD scores."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullLocator
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import save, style
from scripts.pino_comparison_plot import draw_log_violin


def refinement_time(ax, intervals, minutes, colors):
    ax.axhline(minutes[0], color=colors[0], lw=.85, ls=(0, (4, 2)))
    ax.annotate(f'JVP  {minutes[0]:.2f} min', xy=(.97, minutes[0]),
                xycoords=('axes fraction', 'data'), xytext=(0, 3),
                textcoords='offset points', ha='right', va='bottom')
    ax.plot(intervals, minutes[1:], color=colors[1], lw=1.3, marker='o',
            ms=4.5, mec='white', mew=.65)
    for n, duration in zip(intervals, minutes[1:], strict=True):
        ax.annotate(f'{duration:.2f}', (n, duration), xytext=(0, 5),
                    textcoords='offset points', ha='center', va='bottom')
    ax.set_xticks(intervals)
    ax.set_xlabel('BDF2 time intervals')
    ax.set_ylabel('Cold training time (min)')
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.margins(x=.08, y=.15)
    ax.grid(axis='y', color='#dedede', linewidth=.4)


def dot_time(ax, labels, minutes, colors):
    rows = np.arange(len(labels))
    ax.scatter(minutes, rows, c=colors, s=26, edgecolors='white', linewidths=.55, zorder=3)
    for y, duration in zip(rows, minutes, strict=True):
        ax.annotate(f'{duration:.2f}', (duration, y), xytext=(5, 0),
                    textcoords='offset points', va='center')
    ax.set_yticks(rows, labels)
    ax.invert_yaxis()
    ax.tick_params(axis='y', length=0, pad=4)
    ax.set_xlabel('Cold training time (min)')
    ax.xaxis.set_major_locator(MultipleLocator(3))
    ax.set_xlim(0, minutes.max() * 1.15)
    ax.margins(y=.12)
    ax.grid(axis='x', color='#dedede', linewidth=.4)


def distribution_time_figure(samples, minutes, labels, *, timing_view='bars', intervals=None):
    size_mm = [170, 61]
    fig, (error, duration) = plt.subplots(1, 2, figsize=np.array(size_mm) / 25.4)
    fig.subplots_adjust(left=.099, right=.987, bottom=.18, top=.87, wspace=.31)
    colors = ['#E64B35'] + ['#4DBBD5'] * (len(samples) - 1)
    for pos, (values, color) in enumerate(zip(samples, colors, strict=True)):
        draw_log_violin(error, values, pos, color)
    error.set_yscale('log')
    error.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    error.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    error.yaxis.set_minor_locator(NullLocator())
    error.set_ylabel('Five-frame rel. L² error vs. local FD')
    error.set_title('(a)   Error across 64 ellipsoids', loc='left', pad=7)
    duration.set_title('(b)   Training on one RTX 4090', loc='left', pad=7)
    for ax in (error, duration):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='x', length=0, pad=5)
        ax.set_axisbelow(True)
    for ax in ((error, duration) if timing_view == 'bars' else (error,)):
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-.55, len(labels)-.45)
        ax.grid(axis='y', color='#dedede', linewidth=.4)
    if timing_view == 'bars':
        bars = duration.bar(range(len(samples)), minutes, width=.57, color=colors)
        duration.bar_label(bars, fmt='%.2f', padding=3, fontsize=6)
        duration.yaxis.set_major_locator(MultipleLocator(3))
        duration.margins(y=.12)
        duration.set_ylabel('Cold training time (min)')
    elif timing_view == 'line':
        refinement_time(duration, intervals, minutes, colors)
    elif timing_view == 'dot':
        dot_time(duration, labels, minutes, colors)
    else:
        raise ValueError(f'Unknown training-time view: {timing_view}')
    return fig, size_mm


def render(source, output, *, distribution_time=False):
    data = json.loads(source.read_text())
    arms = ['jvp', 'bdf16', 'bdf32', 'bdf64', 'bdf128']
    if (data['times_seconds'] != [0, 1.25, 2.5, 3.75, 5]
            or data['fd_scheme'] != 'centered_7_point_reflected_neumann_rk4'
            or [row['arm'] for row in data['summaries']] != arms):
        raise ValueError('Expected the five paired ice melting arms scored on local FD')
    samples = []
    for summary in data['summaries']:
        cases = [row for row in data['per_case'] if row['arm'] == summary['arm']]
        if [row['case'] for row in cases] != list(range(2, 66)):
            raise ValueError(f"Incomplete or reordered cohort for {summary['arm']}")
        values = np.array([row['pooled'] for row in cases])
        np.testing.assert_allclose(values.mean(), summary['mean_pooled'], rtol=1e-12, atol=0)
        samples.append(values)

    output.parent.mkdir(parents=True, exist_ok=True)
    if distribution_time:
        minutes = np.array([row['cold_seconds'] for row in data['summaries']]) / 60
        if not np.isfinite(minutes).all() or np.any(minutes <= 0) or 'RTX 4090' not in data['gpu']:
            raise ValueError('Expected five measured RTX 4090 training times')
        ticks = ['JVP'] + [f"BDF2-{row['intervals']}" for row in data['summaries'][1:]]
        with plt.rc_context(style()):
            fig, size_mm = distribution_time_figure(
                samples, minutes, ticks, timing_view='bars' if distribution_time is True else distribution_time,
                intervals=[row['intervals'] for row in data['summaries'][1:]])
            save(fig, output, size_mm, edit_label=('JVP', 'AD'))
        return

    means = np.mean(samples, axis=1)
    size_mm = [85, 54]
    with plt.rc_context(style()):
        fig, ax = plt.subplots(figsize=np.array(size_mm) / 25.4)
        fig.subplots_adjust(left=.275, right=.965, bottom=.205, top=.975)
        labels = ['JVP'] + [f"BDF2 ({row['intervals']} intervals)" for row in data['summaries'][1:]]
        positions = [0, 1.25, 2.25, 3.25, 4.25]
        bars = ax.barh(positions, means, height=.54, color=['#E64B35'] + ['#4DBBD5'] * 4)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.tick_params(axis='y', length=0, pad=4)
        ax.margins(x=.27, y=.075)
        ax.xaxis.set_major_locator(MultipleLocator(.001))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: '0' if v == 0 else f'{v:.3f}'))
        ax.set_xlabel('Five-frame rel. L² error vs. local FD')
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#dedede', linewidth=.4)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.bar_label(bars, labels=[f'{value:.6f}' for value in means], padding=3, fontsize=6)
        save(fig, output, size_mm, edit_label=('JVP', 'AD'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output path without extension')
    parser.add_argument('--distribution-time', nargs='?', const='bars', choices=('bars', 'line', 'dot'),
                        help='Show the 64-case error distributions and choose the training-time view')
    args = parser.parse_args()
    render(args.source, args.output, distribution_time=args.distribution_time)
