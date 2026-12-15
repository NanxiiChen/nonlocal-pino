"""Reproduce the unfilled training library comparison from the public case scores."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np

from docs.tasks.ceramic_fem_comparison_figures import log_axis, save, style


DATA = Path(__file__).resolve().parents[1] / 'assets/pino-library-size/electro_ice_library_scores.csv'
SIZES = (32, 64, 128, 256, 512)
SIZE_MM = [170, 60]


def load_scores():
    columns = [f'fixed_{n}' for n in SIZES] + ['online']
    with DATA.open(newline='') as stream:
        table = csv.DictReader(stream)
        if table.fieldnames != ['study', 'case', *columns]:
            raise ValueError('Expected the five fixed libraries and the online control')
        rows = list(table)
    expected = [(name, i) for name, start in [('electropolishing', 0), ('ice_melting', 2)]
                for i in range(start, start + 64)]
    if [(r['study'], int(r['case'])) for r in rows] != expected:
        raise ValueError('Expected both ordered 64-input cohorts')
    values = np.asarray([[float(r[k]) for k in columns] for r in rows])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Expected finite positive relative errors')
    return values.reshape(2, 64, len(columns))


def render(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    titles = ['(a)   Electropolishing, step 15,000', '(b)   Ice melting, step 10,000']
    with plt.rc_context(style()):
        fig, axes = plt.subplots(1, 2, figsize=np.array(SIZE_MM) / 25.4)
        fig.subplots_adjust(left=.093, right=.98, bottom=.185, top=.785, wspace=.30)
        for ax, title, values in zip(axes, titles, load_scores(), strict=True):
            # Select one library for the whole cohort, never a different size per case.
            means = values.mean(axis=0)
            ax.set_title(title, loc='left', pad=6)
            ax.set_xlabel('Training library size')
            ax.set_xscale('log', base=2)
            ax.set_xticks(SIZES, SIZES)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e3e3e3', linewidth=.4)
            ax.tick_params(length=2.5, pad=3)
            log_axis(ax)
            ax.yaxis.set_minor_locator(NullLocator())
            fixed, = ax.plot(SIZES, np.minimum.accumulate(means[:-1]), marker='o', ms=4.1,
                             mec='white', mew=.5, color='#4DBBD5', lw=1.05)
            online = ax.axhline(means[-1], color='#E64B35', lw=1, ls=(0, (4, 2)))
            ax.margins(x=.075, y=.14)
        axes[1].yaxis.set_major_locator(FixedLocator([.001, .00125, .0015, .002, .0025, .003]))
        axes[0].set_ylabel('Rel. L² error')
        fig.legend([fixed, online], ['Fixed training library', 'online sampling'],
                   loc='upper center', ncol=2, columnspacing=2.2, handlelength=2.2)
        save(fig, output, SIZE_MM, edit_label=('Fixed training library', 'Lowest mean'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    render(parser.parse_args().output)
