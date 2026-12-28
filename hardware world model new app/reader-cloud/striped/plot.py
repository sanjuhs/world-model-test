"""Create the comparison plot from the archived complete clocked cases."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

D=Path(__file__).resolve().parent
with (D/'clocked.csv').open() as f:raw=list(csv.DictReader(f))
with (D/'fast.csv').open() as f:fast=list(csv.DictReader(f))
def select(grid,**keys):
    hit,=[r for r in grid if all(r[k]==str(v) for k,v in keys.items())]
    return hit

ink='#182a3d'
muted='#506476'
limit='#ae3029'
names=['Player incl. inference','ROM + collection','Serializers','Link + digital RX','Source clock']
colors=['#184d78','#12776c','#74bcb5','#e6a24b','#8266a4']
fig=plt.figure(figsize=(12,6.6),facecolor='white')
def text(x,y,s,size=11,color=ink,**kw):
    fig.text(x,y,s,fontsize=size,color=color,ha='left',va='center',**kw)
text(.04,.928,'Clock distribution changes the power estimate',22,weight='bold')
text(.04,.867,'Dense 8B W4   /   one sequence   /   85% conditional draft acceptance   /   random switching   /   90% conversion',11,muted)
for x,c,label in zip([.04,.28,.48,.64,.815],colors,names):
    fig.add_artist(Rectangle((x,.779),.014,.025,transform=fig.transFigure,fc=c,ec='none'))
    text(x+.02,.792,label,10.5)
ax=fig.add_axes([.23,.236,.58,.475])
ax.set(xlim=(0,3.75),ylim=(-.5,3.5))
ax.set_xticks([0,1,2,3],['0','1 W','2 W','3 W'])
ax.set_yticks([])
ax.spines[:].set_visible(False)
ax.tick_params(axis='x',colors=muted,length=0,pad=6,labelsize=11)
for x in [0,2,3]:ax.axvline(x,color='#dfE6ec',zorder=0)
for x in [1]:
    ax.axvline(x,color=limit,ls=(0,(4,3)),lw=1.6,zorder=3)
    ax.text(x,3.52,'1 W limit',ha='center',color=limit,fontsize=10,weight='bold')
text(.852,.715,'With stops*',10,muted,weight='bold')
for y,(g,p) in zip([3,2,1,0],[(48,196),(56,138),(64,163),(72,163)]):
    key=dict(groups=g,period=p,mode='random',topology='reserve10')
    r=select(fast,**key)
    def timed(stop):
        return select(raw,**key,source='assumption85',phase='0.6',wiring='nominal',scheme='choice',
                      clock=stop,policy='on')
    s=timed('always')
    a=timed('gaps')
    total=float(s['input_W'])
    def power(*fields):return sum(float(r[k+'_mW']) for k in fields)/1000
    other=[power('ROM','wake','standby','route','tree_idle'),
           power('gear','gear_idle')+float(s['local_correction_mW'])/1000,
           power('forward_phase','analog_floor','wire','receiver'),float(s['clock_mW'])/1000]
    parts=[total-sum(other)]+other
    assert abs(parts[0]-power('draft','attention','KV','broadcast','local_dynamic',
                               'local_idle','activation','buffers','ring','common'))<1e-7
    left=0
    for v,c in zip(parts,colors):
        ax.barh(y,v,.56,left=left,color=c,ec='white',lw=.8,zorder=2)
        left+=v
    Y=.236+.475*(y+.5)/4
    text(.04,Y+.013,f"{float(r['tps']):.1f} tokens/s",13,weight='bold')
    text(.04,Y-.019,f'{g} groups  /  P = {p}',10,muted)
    ax.text(total+.045,y,f'{total:.2f} W',va='center',color=ink,weight='bold',fontsize=10.5)
    text(.86,Y,f"{float(a['input_W']):.2f} W",11,muted)
text(.04,.114,'* Bars keep the 500 MHz storage clock running. The right column assumes free stops during attention and drafting.',10,muted)
text(.04,.066,'Simulation only. The 55 nm cartridge and predictive player lack full-system timing, a routed floorplan and measured draft acceptance.',10,muted)
fig.savefig(D/'power.png',dpi=145)
