"""Native ngspice samples and the width sweep. No waveform interpolation."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def data(path):
    with (HERE/path).open() as f:
        return list(csv.DictReader(f))


def plot():
    dark="#17364b"
    rose="#b13a38"
    teal="#017a73"
    plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","text.color":dark,
                         "axes.labelcolor":dark,"axes.edgecolor":"#b4c8d3",
                         "xtick.color":dark,"ytick.color":dark})
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.35),dpi=125)
    fig.subplots_adjust(left=.075,right=.98,top=.76,bottom=.19,wspace=.22)
    fig.text(.075,.93,"Reading while the next ROM banks wake",fontsize=16,fontweight="bold")
    fig.text(.075,.865,"55 nm transistor simulation   /   85 °C   /   Margins relative to a 1.14 V floor",fontsize=10)
    for ax in (a,b):
        for side in ("top","right","left"): ax.spines[side].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="y",color="#e0e7ed",linewidth=.7)
        ax.set_axisbelow(True)
        ax.axhline(0,color=rose,lw=1.1,linestyle=(0,(4,3)))
    trace=data("trace.csv")
    for field,width,color,label in (("rail_V","512","#708399","Shared rail, 512"),
                                    ("reading_V","640",teal,"Bank, 640"),
                                    ("reading_V","512",rose,"Bank, 512")):
        points=[r for r in trace if r["case"]=="base" and r["parallel"]==width]
        a.plot([float(r["time_ns"])-12 for r in points],
               [(float(r[field])-1.14)*1000 for r in points],color=color,lw=2,label=label)
    a.set_title("One group, aligned read and wake",loc="left",fontsize=11,fontweight="bold")
    a.set(xlim=(-.2,1.4),ylim=(-10,87),yticks=[0,20,40,60],xlabel="Time from first wake (ns)",ylabel="Voltage margin (mV)")
    a.legend(loc="upper left",frameon=False,ncol=3,fontsize=8.5,columnspacing=1)
    rows=data("stress.csv")
    for resistance,color,label in (("20",teal,"Lower impedance"),("50",rose,"Default loop")):
        points=[r for r in rows if r["R_mohm"]==resistance and r["pulse_ns"]=="1"
                and r["step_ps"]=="8" and r["group_delay_ns"]=="1"]
        x=[int(r["parallel"]) for r in points]
        y=[float(r["worst_margin_mV"]) for r in points]
        b.plot(x,y,lw=2,marker="o",label=label,color=color)
        for n,m in zip(x,y):
            b.annotate(f"{m:+.1f}",(n,m),xytext=(0,8 if color==teal else -14),
                       textcoords="offset points",color=color,ha="center",fontsize=9)
    b.set_title("Four groups, 1.188 V and 20% more read charge",loc="left",fontsize=11,fontweight="bold")
    b.set(xlim=(600,1060),ylim=(-39,25),yticks=[-30,-20,-10,0,10],xticks=[640,768,896,1024],
          xlabel="Parallel devices per header stage",ylabel="Worst margin (mV)")
    b.legend(loc="upper left",frameon=False,ncol=2,fontsize=8.5)
    fig.savefig(HERE/"margin.png")


if __name__=="__main__":
    plot()
