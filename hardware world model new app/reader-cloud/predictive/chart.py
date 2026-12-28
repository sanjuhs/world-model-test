"""Single-sequence power across nested component substitutions."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
D=Path(__file__).resolve().parent

def select(path,**keys):
    with (D/path).open() as f:
        rows=[r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in keys.items())]
    return sorted((float(r['tps']),float(r['input_W'])) for r in rows if r['model_B']=='8')

def plot():
    keys=dict(activity='random',profile='local',clocks='on',corner='TT',kv_bits=16,p=.85,draft_policy='serial')
    curves=[('55 nm blocks','#8c3a31',select('../arithmetic/comparison.csv',activity='random',engine='wide',clocks='on')),
            ('ASAP7 local logic  +  55 nm reader and ROM','#15567d',select('player.csv',front='random',**keys)),
            ('ASAP7 local logic  +  reader and ROM goals','#007368',select('player.csv',front='goal',**keys))]
    assert all(len(r)==5 for _,_,r in curves)
    fig=plt.figure(figsize=(10.6,6),facecolor='white')
    fig.text(.084,.912,'Dense 8B   /   Faster decode still exceeds 1 W',fontsize=19,weight='bold',color='#11283a')
    fig.text(.084,.856,'Input power includes inference and conversion. Each dot sizes a different number of 32-wire groups.',fontsize=11,color='#385467')
    ax=fig.add_axes([.085,.205,.877,.578])
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#aabcc3')
    ax.set_xlim(99,186)
    ax.set_ylim(0,6.1)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.tick_params(axis='both',colors='#395466',length=0,pad=7)
    ax.grid(axis='y',color='#d6e0e3',lw=.7)
    ax.axhspan(0,1,color='#e8f3dc')
    ax.axhline(1,ls='--',color='#638049',lw=1.1)
    ax.axvline(150,color='#9ca8b0',lw=.8,ls=':')
    ax.text(185,.35,'1 W limit',color='#466528',ha='right',va='center',fontsize=10)
    ax.text(99,6.32,'Projected input, W',fontsize=11,color='#11283a')
    for i,(name,color,points) in enumerate(curves):
        x,y=zip(*points)
        ax.plot(x,y,lw=2.5,color=color,marker='o',ms=6)
        ax.text(100.2,y[0]+[.75,.8,-.60][i],name,color=color,fontsize=10.5,weight='bold',
                bbox=dict(facecolor='none',edgecolor='none',pad=1.3))
        ax.text(x[-1]+1.5,y[-1],f'{y[-1]:.2f} W',color=color,va='center',weight='bold',fontsize=10.5)
        ax.text(x[3]+1.15,y[3]+[.18,.17,-.32][i],f'{y[3]:.2f}',color=color,fontsize=10)
    ax.set_xlabel('Tokens per second on one sequence',labelpad=10,color='#11283a',fontsize=11)
    fig.text(.084,.045,'Synthetic 85% proposal acceptance  •  2,048-token prefix  •  random activity  •  TT estimates  •  predictive 7 nm logic',fontsize=9.8,color='#486070')
    fig.savefig(D/'comparison.png',dpi=160)
if __name__=='__main__':plot()
