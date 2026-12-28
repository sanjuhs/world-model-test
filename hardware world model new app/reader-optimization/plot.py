"""Build the overview directly from the archived CSVs."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from budget import read, HERE, DEST

INK, DIM, LINE = "#132c40", "#486074", "#d9e1e6"
TEAL, BLUE, RED = "#007564", "#2863ad", "#b14a1a"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,
                     "axes.labelcolor":DIM,"xtick.color":DIM,"ytick.color":DIM,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":LINE,
                     "axes.axisbelow":True,"xtick.major.size":0,"ytick.major.size":0})


def overview():
    fig, ax = plt.subplots(1, 2, figsize=(13.2, 6.4), gridspec_kw={"width_ratios":[.96,1.15]})
    fig.subplots_adjust(left=.075, right=.963, top=.745, bottom=.24, wspace=.31)
    fig.text(.042,.911,"An 8B player has two different bandwidth problems",fontsize=21,weight="bold")
    fig.text(.042,.854,"Modeled single-stream decode   /   4-bit weights with scales   /   2,048-token context",fontsize=12,color=DIM)
    left,right = ax
    for a, title in zip(ax, ("Stream every token at 10 tokens/s", "Load once and decode in the player")):
        a.set_title(title,loc="left",pad=17,fontsize=13,color=INK,weight="bold")
        a.grid(axis="y",color=LINE,lw=.85)
    source = read(DEST/"system.csv")
    for tag,label,c,off in (("random","Random",BLUE,-.18),("correlated","Correlated",TEAL,.18)):
        rows = {int(r["lanes_per_clock"]): r for r in source if r["design"]=="light_reduced"
                and r["traffic"]==tag and r["buffer_pairs"]=="1" and r["macro"]=="256x128"
                and r["IO_V"]=="1.08"}
        values = [float(rows[n]["scenario_input_W"]) for n in (8,16,32,64)]
        bars=left.bar(np.arange(4)+off,values,.335,color=c,label=label)
        bars[-1].set_hatch("////")
        bars[-1].set_edgecolor("white")
        bars[-1].set_linewidth(0)
        left.bar_label(bars,fmt="%.3f",fontsize=9,color=INK,padding=5)
    left.set_xticks(range(4),["8","16","32","64*"])
    left.set_xlabel("Data lanes per forwarded clock",labelpad=10)
    left.set_ylabel("Estimated input power (W)",labelpad=8)
    left.set_ylim(0,1.49)
    left.yaxis.set_major_locator(MultipleLocator(.25))
    left.axhline(1,color=RED,ls="--",lw=1.6)
    left.legend(loc="lower left",ncol=2,frameon=True,facecolor="white",framealpha=1,edgecolor="white",fontsize=9)
    table = read(DEST/"resident.csv")
    for core,c in [(3072,TEAL),(2048,BLUE),(1536,DIM)]:
        subset = [r for r in table if r["name"]=="W4" and r["context"]=="2048" and int(r["peak_GMACs"])==core
                  and int(r["effective_memory_GBs"])<=1280]
        x,y=zip(*[(float(r["effective_memory_GBs"]),float(r["sustained_tps"])) for r in subset])
        right.plot(x,y,color=c,lw=2.5,marker="o",ms=4.0)
        right.text(1310,y[-1],str(core/1000),va="center",color=c,weight="bold",fontsize=10)
    right.axhline(150,color=RED,ls="--",lw=1.6)
    right.text(389,156,"150 target",fontsize=10,color=RED)
    mark=next(float(r["sustained_tps"]) for r in table if r["name"]=="W4" and
              r["context"]=="2048" and r["peak_GMACs"]=="2048" and r["effective_memory_GBs"]=="768")
    right.scatter([768],[mark],s=105,edgecolors="white",color=BLUE,zorder=5)
    right.annotate(f"{mark:.0f} tokens/s",xy=(768,mark),xytext=(485,209),fontsize=10,color=BLUE,
                   arrowprops={"arrowstyle":"->","color":BLUE,"lw":1.3})
    right.set_ylim(40,265)
    right.set_xlim(350,1460)
    right.set_xticks([384,576,768,1024,1280])
    right.set_yticks([50,100,150,200,250])
    right.set_xlabel("Usable local memory bandwidth (GB/s)",labelpad=10)
    right.set_ylabel("Simulated tokens/s",labelpad=8)
    right.text(1450,253,"Peak TMAC/s",ha="right",fontsize=9,color=DIM)
    fig.text(.042,.096,"1.08 V I/O, lighter path, one SRAM pair, 50 mW allowance",color=DIM,fontsize=9.5)
    fig.text(.042,.053,"and 90% efficiency. *64 lanes failed typical setup timing.",color=DIM,fontsize=9.5)
    fig.text(.535,.096,"Tile scheduler with 70% compute utilization and 2% stall probability.",color=DIM,fontsize=9.5)
    fig.text(.535,.053,"Throughput projections assume larger hardware and a separate power budget.",color=DIM,fontsize=9.5)
    fig.savefig(HERE/"comparison.png",dpi=158)
    plt.close(fig)


if __name__ == "__main__":
    overview()
