"""Render the dense 8B comparisons from verified CSV tables only."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

HERE=Path(__file__).resolve().parent
def table(file):
    with (HERE/file).open() as f:
        return list(csv.DictReader(f))

def main():
    navy,slate,green,blue,red='#172c40','#52697d','#00796f','#3866ba','#bc482b'
    data=table('system_cost.csv')
    p=table('ceilings.csv')
    sizes=[48,56,64,72,84]
    def matches(t,g):
        return int(t['groups'])==g and t['layout']==('original' if g==72 else 'ordered')
    def player(g,front,logic):
        r,=[t for t in data if matches(t,g) and
            [t[c] for c in ('load_fF','merge_activity','bank_layout','extra_Q_fF','front','local')]==
            ['200','merge','macros','56',front,logic]]
        return r
    plt.rcParams.update({'text.color':navy,'axes.labelcolor':slate,'xtick.color':slate,'ytick.color':slate,
                         'font.family':'DejaVu Sans','font.size':10})
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={'width_ratios':[1.16,1]})
    fig.subplots_adjust(left=.074,right=.973,bottom=.235,top=.754,wspace=.30)
    fig.text(.038,.916,'Dense 8B  /  What still costs power at 150 tokens per second',fontsize=19,weight='bold')
    fig.text(.038,.861,'Single sequence  •  Synthetic 85% conditional acceptance  •  4,096 replies of 512 tokens  •  90% power conversion',color=slate,fontsize=11)
    for ax in (a,b):
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#bfced9')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dee6eb',linewidth=.8)
        ax.tick_params(axis='both',length=0,pad=7)
    a.set_title('Projected input power at full speed',loc='left',fontsize=13,weight='bold',pad=14)
    a.set_ylabel('Watts'); a.set_xlabel('Mean decode rate, tokens/s',labelpad=9)
    a.set_ylim(0,7.7);a.set_xlim(99,179);a.set_xticks([100,115,130,145,160,175])
    a.axhline(1,ls='--',color=slate,lw=1)
    a.axvline(150,ls=':',color=slate,lw=1)
    a.text(101,.48,'1 W limit',fontsize=9,color=slate)
    for tag,col,f,l in [('55 nm reader, ROM, arithmetic and handoff',red,'random','tap16'),
                        ('55 nm reader and ROM',blue,'random','goal'),
                        ('Aggressive component goals',green,'goal','goal')]:
        pts=[player(g,f,l) for g in sizes]
        x=[float(r['aggregate_tps']) for r in pts]
        y=[float(r['input_W']) for r in pts]
        a.plot(x,y,marker='o',color=col,lw=2.2,ms=5,label=tag)
        a.annotate(f'{y[3]:.2f} W',(x[3],y[3]),xytext=(4,15 if col==red else 8 if col==blue else -22),
                   textcoords='offset points',color=col,weight='bold',fontsize=9)
    a.legend(frameon=False,fontsize=9,loc='upper left',bbox_to_anchor=(-.017,1.014))
    b.set_title('84 groups paced to 150 tokens/s',loc='left',fontsize=13,weight='bold',pad=14)
    row,=[r for r in p if matches(r,84) and int(r['target'])==150]
    scales=[100,70,50,35,34]
    vals=[100*int(row['joint' if s==100 else f'joint_{s}pct'])/int(row['replies']) for s in scales]
    b.set_ylabel('Replies meeting rate and power limits')
    b.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100))
    b.set_xlabel('Remaining ROM, link and local work cost',labelpad=9)
    b.set_ylim(0,112)
    b.set_xticks(range(len(scales)),[f'{s}%' for s in scales])
    b.axhline(95,ls='--',color=slate,lw=1)
    b.text(-.35,98,'95% of replies',fontsize=9,color=slate)
    b.bar(range(len(vals)),vals,width=.63,color=[green if v>=95 else '#90a8c5' for v in vals])
    for k,v in enumerate(vals):
        b.text(k,v+2.4,f'{v:.1f}%',ha='center',fontsize=10,weight='bold')
    fig.text(.04,.085,'Each point is a different group count. The 55 nm cases use random traffic and retain assumed KV, attention and draft prices.',fontsize=10,color=slate)
    fig.text(.04,.041,'The right panel varies three energy goals together at fixed speed. It gives requirements for future hardware. No complete device was measured.',fontsize=10,color=slate)
    fig.savefig(HERE/'tradeoff.png',dpi=155,facecolor='white')
    plt.close(fig)
if __name__=='__main__': main()
