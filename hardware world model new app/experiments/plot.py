"""Render two system decisions directly from the CSV outputs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PANEL = "#162D42"
TEAL = "#00796C"
BLUE = "#2861A0"
RUST = "#B74C16"
GREY = "#546678"


def read(name):
    with (ROOT / "data" / name).open() as f:
        return list(csv.DictReader(f))


def draw():
    speeds, cases = read("speeds.csv"), read("combined.csv")
    plt.rcParams.update({"font.size": 11, "text.color": PANEL, "axes.labelcolor": PANEL,
                         "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#BAC8CC"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.85))
    fig.subplots_adjust(left=0.072, right=0.98, bottom=0.215, top=0.745, wspace=0.25)
    fig.text(.038, .91, "Can an 8B model deliver 10 tokens/s below 1 W?",
             fontsize=20, fontweight="bold")
    fig.text(.038, .85, "Simulated batch-one decode     /     2,048 cached tokens     /     4-bit weights + 6.25% scales     /     512 lanes",
             fontsize=11.5, color=GREY)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE6E9")
    a.set_title("Throughput as lane speed increases", loc="left", pad=12, weight="bold")
    a.set(xlim=(0.25, 2.55), ylim=(0, 22), yticks=range(0, 21, 5),
          xlabel="Raw rate per lane (Gbit/s)", ylabel="Sustained tokens/s")
    a.axhline(10, ls="--", lw=1.3, color=GREY)
    for arch, color, label in [("near", TEAL, "Near-ROM compute"),
                               ("storage", BLUE, "Storage-only disc")]:
        r = [x for x in speeds if x["arch"] == arch and x["model_B"] == "8"
             and float(x["raw_Gbps"]) <= 2.5]
        a.plot([float(x["raw_Gbps"]) for x in r], [float(x["sustained_tps"]) for x in r],
               linewidth=2.6, color=color, label=label)
        y = float(next(x["sustained_tps"] for x in r if x["raw_Gbps"] == "1"))
        a.scatter(1, y, s=60, color=color, edgecolors="white", zorder=5)
        a.annotate(f"{y:.2f}", (1, y), xytext=(6, 7 if arch == "near" else -19),
                   textcoords="offset points", color=color, weight="bold")
    a.legend(loc="lower right", frameon=False, fontsize=10)
    b.set_title("Storage-only power at 10 tokens/s", loc="left", pad=12, weight="bold")
    b.set(xlim=(0, 1.04), ylim=(0.6, 1.3), yticks=[.6, .8, 1, 1.2],
          xlabel="Additional endpoint energy (pJ per payload bit)", ylabel="Modeled power (W)")
    b.axhline(1, ls="--", lw=1.3, color=GREY)
    for case, traffic, color, label in [
            ("heavy_contact", "random", RUST, "Heavy load · random"),
            ("nominal", "random", BLUE, "Nominal · random"),
            ("nominal", "quantized", TEAL, "Nominal · correlated")]:
        r = [x for x in cases if x["case"] == case and x["traffic"] == traffic
             and float(x["raw_Gbps"]) == 1 and float(x["endpoint_pJ_bit"]) <= 1]
        b.plot([float(x["endpoint_pJ_bit"]) for x in r], [float(x["achieved_W"]) for x in r],
               color=color, label=label, lw=2.5)
        x = float(r[0]["max_endpoint_pJ_bit_at_target"])
        b.scatter(x, 1, s=60, color=color, edgecolors="white", zorder=5)
        b.annotate(f"{x:.2f}", (x, 1), xytext=(-11, -20 if color == TEAL else 11),
                   textcoords="offset points", color=color, weight="bold")
    b.legend(loc="upper left", frameon=False, fontsize=9.5)
    fig.text(.039, .055, "Left dots mark 1 Gbit/s. The scheduler assumes an error-free link.     "
             "Right dots mark the remaining endpoint budget at 1 Gbit/s.", color=GREY, fontsize=10)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "system.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
