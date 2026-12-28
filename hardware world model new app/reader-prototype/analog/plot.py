"""Plot simulated energy and one raw transistor-level transient."""
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def plot():
    with (HERE/'schedule.csv').open() as f:
        target = [row for row in csv.DictReader(f) if row['mode'] == 'target']
    target.sort(key=lambda r: (r['traffic'] != 'random', r['path']))
    frame = np.loadtxt(HERE/'frame.csv', delimiter=',', skiprows=1)
    navy, blue, amber, green = '#172b3e', '#3266a9', '#be5919', '#087b70'
    plt.rcParams.update({'font.size': 10, 'text.color': navy, 'axes.labelcolor': navy,
                         'xtick.color': navy, 'ytick.color': navy})
    fig, (ax, wave) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.subplots_adjust(left=.14, right=.98, bottom=.15, top=.77, wspace=.32)
    fig.suptitle('ngspice   /   Eight data wires and a 1 GHz forwarded clock', x=.04,
                 y=.97, ha='left', fontsize=16, weight='bold')
    for a in [ax, wave]:
        for sp in a.spines.values():
            sp.set_visible(False)
        a.tick_params(length=0, pad=6)
        a.set_axisbelow(True)
    ax.set_title('At 5.3125 Gb/s useful', loc='left', weight='bold', pad=12)
    for i, row in enumerate(target):
        data = float(row['tx_data_mW']) + float(row['rx_data_mW'])
        clk = float(row['active_mW']) - data
        ax.barh(i, data, color=blue, height=.55, label='Data' if not i else None)
        ax.barh(i, clk, color=amber, height=.55, left=data, label='Clock' if not i else None)
        ax.text(data+clk+.25, i, f'{data+clk:.2f}', va='center')
    ax.set_yticks(range(4), labels=['Random · fixed', 'Random · joint',
                                  '4-bit · fixed', '4-bit · joint'])
    ax.grid(axis='x', color='#dbe2ec')
    ax.set(xlim=(0, 18.5), ylim=(4.18, -.5), xlabel='Supply power per slice (mW)')
    ax.legend(frameon=False, loc='lower left', ncol=2)
    wave.set_title('Removable path, lane 0 at 1.2 V', loc='left', weight='bold', pad=12)
    t = frame[:, 0] / 1000
    wave.plot(t, frame[:, 5], c=blue, lw=2.0, label='Data pad')
    wave.plot(t, frame[:, 13], c=amber, lw=1.7, label='Clock pad')
    edge = np.where((frame[1:, -1] >= .6) & (frame[:-1, -1] < .6))[0]
    x = t[edge] + (.6-frame[edge,-1]) * (t[edge+1]-t[edge])/(frame[edge+1,-1]-frame[edge,-1])
    wave.scatter(x, np.interp(x, t, frame[:,14]), color=green, zorder=4, s=28,
                 label='RX decision')
    wave.grid(axis='y', color='#dbe2ec')
    wave.set(xlim=(0, 5), ylim=(-.55, 1.42), yticks=[0, .3, .6, .9, 1.2],
             xlabel='Time into first random frame (ns)', ylabel='Voltage (V)')
    wave.legend(frameon=False, loc='lower center', ncol=3, fontsize=8.8,
                handlelength=1.4, columnspacing=1.1)
    fig.savefig(HERE / 'analog.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    plot()
