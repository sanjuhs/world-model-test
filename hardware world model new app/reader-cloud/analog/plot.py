"""Render the archived native Vref trace and analog rail split."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


HERE=Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.bottom':False,'axes.spines.left':False,
                         'text.color':'#20394d','xtick.color':'#20394d','ytick.color':'#20394d'})
    fig, (left,right)=plt.subplots(1,2,figsize=(13,5))
    fig.subplots_adjust(top=.76, bottom=.24, left=.075, right=.955, wspace=.38)
    fig.text(.035,.90,'32 wires sampled together at 2 Gb/s per wire',weight='bold',fontsize=18)
    fig.text(.035,.835,'Four-phase transistor simulation    /    50 Ω reference with 10 pF bypass    /    0.30 V swing    /    1.0 pF load per wire')
    trace=read('sample.csv')
    for corner,color,tag in [('tt','#186678','TT   27 °C'),('ss','#b64f35','SS   125 °C')]:
        data=[r for r in trace if r['name']==corner+'_ports']
        left.plot([float(r['ps'])/1000 for r in data],
                  [float(r['ref_mV'])-150 for r in data],color=color,label=tag,lw=1.25)
    left.set_title('Shared reference deviation',loc='left',weight='bold')
    left.grid(axis='y',lw=.7,color='#d8e2e6')
    left.set_ylabel('mV relative to 150 mV')
    left.set_xlabel('Time from the first select pulse (ns)')
    left.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,fontsize=10)
    left.set_xlim(0,4)
    left.set_ylim(-.3,.5)
    right.set_title('Typical corner rail energy',loc='left',weight='bold')
    by_name={r['name']:r for r in read('handoff.csv')+read('idle.csv')}
    keys=['tt_ports','tt_ports_quant','tt_idle']
    values=np.zeros(3)
    for fields,label,color in [(('tx_io',),'Wire','#215c79'),(('tx_mux','tx_core'),'TX logic','#4097ac'),
                                (('rx_core',),'Receiver','#4a8663'),(('tx_clk','rx_clk'),'Local clocks','#be8542'),
                                (('refbias',),'Reference','#875d7f')]:
        part=np.array([sum(float(by_name[k][field+'_fJ']) for field in fields) for k in keys])
        right.barh(np.arange(3),part,left=values,height=.56,color=color,label=label)
        values+=part
    for i,v in enumerate(values):
        right.text(v+1,i,f'{v:.1f}',va='center')
    right.set_yticks(range(3),['Random','Correlated','Idle'])
    right.invert_yaxis()
    right.set_xlim(0,106)
    right.set_xlabel('fJ per wire per 500 ps slot')
    right.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=5,
                 fontsize=9,frameon=False,handlelength=1,columnspacing=.9,handletextpad=.4)
    for ax in (left,right):
        ax.tick_params(length=0,pad=5)
    fig.text(.035,.025,'Random reference waveforms use 256 transmitted bits. Idle keeps the phase trees running. Clock transport and phase generation are external.',fontsize=10)
    fig.savefig(HERE/'array.png',dpi=150)


if __name__=='__main__':
    main()
