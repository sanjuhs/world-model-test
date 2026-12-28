"""Rebuild the dense design sensitivity and 55 nm breakdown figure."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from system import forecast,HERE,rows
from boundary import case

plt.rcParams.update({'font.size':10,'text.color':'#17293b','axes.labelcolor':'#33485a',
                     'xtick.color':'#33485a','ytick.color':'#33485a','axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.7),width_ratios=[1,1.18])
fig.subplots_adjust(left=.15,right=.968,bottom=.25,top=.75,wspace=.37)
fig.text(.03,.912,'Dense 8B  /  Can the player sustain 150 tokens per second?',size=18,weight='bold')
fig.text(.03,.846,'One user   •   2,048-token prefix   •   4-bit weights with 16-bit scales   •   90% supply efficiency',size=11)
r=forecast(8,150)
blocks={'MACs + handoff':['scaled_MAC','bridge'],'ROM + sleep switches':['ROM_read','ROM_static','ROM_wake'],
        'KV + attention':['KV','attention'],'Data + digital reader':['data','framing','parity'],
        'Clocks':['forwarded','phase'],'Other + reserve':['common','misc','reserve']}
values=[sum(r[x+'_W'] for x in parts)/.9 for parts in blocks.values()]
a.set_title('55 nm block estimates + allowances',loc='left',weight='bold',pad=13)
a.barh(range(6),values,color=['#104963','#2c7586','#2c7586','#2c7586','#2c7586','#8ea7b2'],height=.61)
a.set_yticks(range(6),blocks)
a.invert_yaxis()
a.tick_params(length=0,pad=7)
for i,v in enumerate(values):a.text(v+.08,i,f'{v:.2f}',va='center')
a.set(xticks=[],xlim=(0,5.15),xlabel=f'Input power by function  /  {sum(values):.2f} W total')
a.xaxis.labelpad=14
b.set_title('Mixed-node goals with growing context',loc='left',weight='bold',pad=13)
data=rows('continuous.csv')
cases=[x for x in data if x['model_B']=='8' and x['target_tps']=='100' and
       x['rejection_bursts']=='1' and x['p1']=='0.85' and x['utilization']=='0.7']
b.axhspan(.6,1,xmin=30/85,xmax=80/85,color='#e2f4eb')
b.axhline(1,color='#566975',linestyle='--',lw=1)
b.axvline(100,color='#566975',linestyle='--',lw=1)
b.axvline(150,color='#566975',linestyle='--',lw=1)
b.text(124,.65,'100–150 tokens/s below 1 W',ha='center',color='#147255',weight='bold')
b.set_axisbelow(True)
b.grid(axis='y',color='#dde5e9',lw=.8)
b.plot([float(x['aggregate_tps']) for x in cases],[float(x['full_input_W']) for x in cases],
       lw=2,color='#174a6c')
for x in cases:
    t,w=float(x['aggregate_tps']),float(x['full_input_W'])
    b.scatter([t],[w],s=50,color='#087b5f' if 100<=t<=150 and w<1 else '#bb592c',zorder=3)
    b.annotate(f"{int(x['data_pins']):,}",xy=(t,w),xytext=(1,17 if x['groups']=='52' else 11),textcoords='offset points',ha='center',size=9)
b.set(xlim=(70,155),ylim=(.60,1.22),yticks=[.6,.7,.8,.9,1.,1.1,1.2],
      xticks=[70,80,90,100,110,120,130,140,150],xlabel='Aggregate tokens/s   •   Labels show data wire count',
      ylabel='Mean input power (W)')
b.tick_params(length=0,pad=6)
fig.text(.03,.078,'Left   122 groups of 32 wires, random traffic, clocks running.   Right   4,096 simulated 512-token replies, 85% draft acceptance with rejection bursts.',size=10)
fig.text(.03,.032,'Both are projections. No idle padding. The advanced-node case assumes 70% compute utilization and four low-bit operations per attention MAC.',size=10,color='#5a6878')
fig.savefig(HERE/'design.png',dpi=155)
