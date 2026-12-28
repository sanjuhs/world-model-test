"""Rebuild the dense design sensitivity and 55 nm breakdown figure."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from system import forecast,HERE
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
b.set_title('Mixed-node design goals with two drafts',loc='left',weight='bold',pad=13)
p=np.linspace(.55,1,100)
for label,colour,kw in [('Shared prefix','#00786b',{}),('Read prefix 3×','#b15828',dict(cache_share=False)),('MAC cost +25%','#6652a4',dict(mac_pJ=.25))]:
    b.plot(p,[case(accept=x,**kw)['joint_ceiling_tps'] for x in p],lw=2.4,label=label,color=colour)
b.set_axisbelow(True)
b.grid(axis='y',color='#dae3e7',lw=.8)
b.axhline(150,color='#152839',linestyle='--',lw=1.1)
cut=case()['min_equal_acceptance']
b.plot(cut,150,'o',markersize=7,color='#00786b')
b.annotate('84.5% required',xy=(cut,150),xytext=(.602,161),arrowprops=dict(arrowstyle='->',color='#00786b'),color='#00786b')
b.set(xlim=(.55,1),ylim=(85,184),yticks=[90,110,130,150,170],xlabel='Conditional acceptance per draft step',ylabel='Tokens/s within 1 W')
b.tick_params(length=0,pad=5)
b.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
b.legend(loc='lower right',frameon=False,fontsize=9)
fig.text(.03,.078,'Left   119 groups of 32 data wires, random traffic, continuously clocked.   Right   43 groups, fixed, using the most aggressive energy targets.',size=10)
fig.text(.03,.032,'Both are projections. The handoff fails slow timing. No 28, 12 or 7 nm implementation or trained-model trace has validated the targets.',size=10,color='#5a6878')
fig.savefig(HERE/'design.png',dpi=155)
