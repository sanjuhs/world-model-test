"""Compare per-rail cost and timing guard on random data."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open() as f:
        return [r for r in csv.DictReader(f) if r['traffic']=='random' and
                float(r['gbps']) == 2 and float(r['vio']) == .30]


def plot():
    data = read('results.csv')
    bare = [r for r in data if r['series']=='grid']
    mux = [next(r for r in read('launch.csv') if r['series']=='cq' and
                r['skew_ps']=='-200' and r['cq_ps']=='150'),
           next(r for r in read('launch.csv') if r['series']=='heavy')]
    rows = [bare[0], mux[0], bare[1], mux[1]]
    colors = ['#2b526d','#4281ad','#19857f','#e4923e','#97567d']
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.spines.left':False, 'axes.spines.bottom':False, 'text.color':'#192f46'})
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.7))
    fig.subplots_adjust(left=.075,bottom=.26,right=.975,top=.77,wspace=.30)
    fig.text(.035,.91,'Split-rail DDR at 2 Gb/s per wire',fontsize=20,weight='bold')
    fig.text(.035,.85,'ICsprout55 TT simulation    /    1.20 V core, 0.30 V I/O    /    128 random bits across two adjacent wires')
    for ax in (a,b):
        ax.grid(axis='y',color='#dde4ea',linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    a.set_title('Line and receiver energy',loc='left',weight='bold')
    bottom=np.zeros(4)
    for key,label,color in zip(['mux_core','tx_core','tx_io','rx_core','rx_clk'],
                                ['TX mux','TX predrive','TX I/O','RX core','RX clock'],colors):
        h=np.array([float(r[key+'_fJ']) for r in rows])
        a.bar(np.arange(4),h,bottom=bottom,label=label,color=color,width=.66)
        bottom+=h
    for i,r in enumerate(rows):
        a.text(i,bottom[i]+5,f"{float(r['total_fJ']):.1f}",ha='center',fontsize=10)
    a.set_xticks(range(4),['0.8 pF\nSerial','0.8 pF\nMux','3.2 pF\nSerial','3.2 pF\nMux'])
    a.set_ylim(0,222)
    a.set_ylabel('fJ per transmitted bit')
    a.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,
             columnspacing=1.0,handlelength=1,handletextpad=.4,fontsize=9)
    b.set_title('Serialized input timing',loc='left',weight='bold')
    for p,color in [(.8,colors[2]),(3.2,colors[4])]:
        xx, yy = zip(*sorted((int(r['skew_ps']),float(r['pad_margin_mV'])) for r in data if float(r['pF'])==p))
        b.plot(xx,yy,'-o',lw=2,color=color,label=f'{p} pF')
    b.axhline(25,ls='--',color='#555b65',lw=1,label='25 mV guard')
    b.set_xticks([-250,-150,-50,50,150,250])
    b.set_ylabel('Minimum signed pad margin (mV)')
    b.set_xlabel('Data launch offset (ps), positive is later')
    b.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,fontsize=9)
    fig.text(.035,.04,'Serial cases bypass the TX mux. Mux cases use 150 ps arrival and 200 / 250 ps select advance. Forwarded clock excluded.',fontsize=10)
    fig.savefig(HERE / 'comparison.png',dpi=150)


if __name__ == '__main__':
    plot()
