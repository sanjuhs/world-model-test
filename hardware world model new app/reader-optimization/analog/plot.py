"""Plot the same random-byte workload on the two removable channel designs."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / 'results.csv').open() as src:
        data = {(row['design'], int(row['lanes']), float(row['swing_V'])): row
                for row in csv.DictReader(src) if row['traffic'] == 'random' and row['path'] == 'C'}
    navy, teal, orange, purple = '#173349', '#007b70', '#be5416', '#7655a8'
    plt.rcParams.update({'font.size': 10, 'axes.labelcolor': navy, 'text.color': navy,
                         'xtick.color': navy, 'ytick.color': navy})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    fig.subplots_adjust(top=.77, bottom=.18, left=.065, right=.98, wspace=.25)
    fig.suptitle('Shared clock   /   1 GHz, random bytes, removable path', x=.04,
                 y=.97, ha='left', weight='bold', size=16)
    for ax in (left, right):
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis='y', color='#dbe4ef')
        ax.set_axisbelow(True)
    left.set_title('Analog power per eight wires', weight='bold', loc='left', pad=12)
    widths = [8, 16, 32, 64]
    for cfg, color, name in [('nominal', navy, 'Original'), ('light_reduced', teal, 'Lighter')]:
        for v, marker in [(1.20, 'o'), (1.08, 's')]:
            y = [float(data[cfg,n,v]['target_mW_per8']) for n in widths]
            left.plot(widths, y, color=color, marker=marker, ls='-' if v==1.2 else '--',
                      lw=2, label=f'{name}, {v:.2f} V')
    left.set(xlabel='Data wires per clock', ylabel='Projected mW at target duty',
             xticks=widths, ylim=(0, 22), yticks=[0, 4, 8, 12, 16, 20])
    left.legend(loc='upper right', ncol=2, frameon=False, fontsize=9)
    right.set_title('Clock guard at the receiver, original load', weight='bold', loc='left', pad=12)
    right.axvspan(.78, 1.08, facecolor='#fcf0df', zorder=-2)
    right.text(.795, 395, 'Below library range', color='#965219', va='center', size=9)
    for n, color in zip(widths, [navy, teal, purple, orange]):
        x = [.8,.9,1,1.08,1.2]
        values = [data['nominal',n,v]['rx_clock_margin_mV'] for v in x]
        right.plot(x, [float(q) if q else float('nan') for q in values], marker='o',
                   color=color, lw=2, label=f'{n} wires')
    right.text(.795, 35, '32 and 64 fail at 0.80 V', color='#965219', size=9)
    right.set(xlabel='Supply voltage (V)', ylabel='Clock guard (mV)', ylim=(0,425),
              xlim=(.78,1.22), xticks=x)
    right.legend(loc='lower right', ncol=1, fontsize=9, frameon=False)
    fig.savefig(HERE / 'sharing.png', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    main()
