"""Recreate summary figure from local simulation reports."""
from architectures import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
import numpy as np

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#BBCAD1','text.color':'#1B3241',
                     'xtick.color':'#3E5968','ytick.color':'#3E5968','axes.labelcolor':'#3E5968'})
fig,(a,b)=plt.subplots(1,2,figsize=(13.2,6.3),gridspec_kw={'width_ratios':[.9,1.12]})
fig.subplots_adjust(top=.73,bottom=.23,left=.12,right=.965,wspace=.29)
fig.text(.038,.911,'The reader draws less power. At 2 Gb/s, 512 lanes still fall short of 100 tokens/s.',weight='bold',size=18)
fig.text(.038,.85,'ICsprout55 block simulations at typical conditions   /   One sequence, four-bit weights and one 16-bit scale per 64 weights',size=11)
a.set_title('Reader only at 10 tokens/s',loc='left',fontweight='bold',pad=15)
colors=['#594778','#45699A','#008178']
names=['8-lane SDR','32-lane SDR','32-lane DDR']
old=rows('../reader-prototype/combined.csv')
mid=rows('../reader-optimization/data/system.csv')
new=rows('reader.csv')
for i,t in enumerate(('correlated','random')):
    early=next(float(r['projected_512_W']) for r in old if r['rc']=='global' and r['schedule']=='target' and r['path']=='C' and r['traffic']==t)
    prev=next(float(r['reader_W']) for r in mid if r['design']=='light_reduced' and r['IO_V']=='1.08' and r['lanes_per_clock']=='32' and r['traffic']==t)
    lat=next(float(r['reader_W']) for r in new if r['payload_Gbps']=='340' and r['traffic']==('random' if i else 'quantized'))
    ypos=np.array([2,1,0])+.17-i*.34
    vals=[early,prev,lat]
    a.barh(ypos,vals,color=colors,alpha=1 if i else .56,height=.27)
    for y,val in zip(ypos,vals):
        a.text(val+.032,y,f'{val:.3f}',va='center',fontsize=9)
a.set_xlim(0,1.52)
a.set_yticks([2,1,0],names)
a.set_xticks([0,.5,1,1.5])
a.set_xlabel('Projected W across 512 lanes')
a.grid(axis='x',color='#E3E9EB')
a.set_axisbelow(True)
a.tick_params(axis='y',length=0)
a.text(0,-.27,'Upper bar   Correlated       Lower bar   Random',transform=a.transAxes,size=9)
b.set_title('Projected decode at 2 Gb/s per data wire',loc='left',fontweight='bold',pad=15)
b.axhspan(100,150,color='#E2F2ED',zorder=0)
b.text(6050,123,'Goal',ha='right',weight='bold',color='#006857')
for model,k,col,ls,label in [(8,0,'#008178','-','8B dense'),(14,0,'#594778','-','14B dense'),
                            (8,2,'#C75A21','--','8B with two proposals')]:
    points=[r for r in rows('speed.csv') if r['model_B']==str(model) and r['context']=='2048'
           and r['lane_Gbps']=='2' and r['proposals']==str(k)
           and (k==0 or r['conditional_acceptance']=='0.7')]
    b.plot([int(r['lanes']) for r in points],[float(r['mean_tps']) for r in points],
           marker='o',ms=4.5,lw=2.0,ls=ls,color=col,label=label)
b.set_xticks([512,1536,3072,4096,5120,6144])
b.set_xlim(380,6300)
b.set_ylim(0,325)
b.set_yticks([0,50,100,150,200,250,300])
b.set_xlabel('Data wires, excluding clocks and returns')
b.grid(axis='y',color='#E3E9EB')
b.set_axisbelow(True)
b.set_ylabel('Mean output tokens/s')
b.legend(loc='lower center',frameon=False,ncol=3,fontsize=8.8,bbox_to_anchor=(.5,-.32),columnspacing=1.5)
fig.text(.038,.038,'The designs change load, protocol and logic together. Speed assumes 2k context and fast internal memory. The draft case assumes 70% acceptance and more compute.',fontsize=9)
fig.savefig(Path(__file__).with_name('study.png'),dpi=150)
