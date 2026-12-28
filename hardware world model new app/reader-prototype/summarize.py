"""Join matched analog and digital workloads, preserving the accounting boundaries."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent


def read(name):
    with (BASE / name).open() as f:
        return list(csv.DictReader(f))


def combine():
    digital = read("digital/results/power.csv")
    electrical = read("analog/schedule.csv")
    assert len(electrical) == 8
    results = []
    for a in electrical:
        mode = {"quantized": "correlated", "random": "random"}[a["traffic"]]
        assert int(a["guard_pass"]) == 1
        assert int(a["verified_bits"]) == int(a["offered_bits"]) == 27200
        rate = int(a["verified_bits"]) * 1000 / int(a["duration_ps"])
        for rc in ("global", "length"):
            d, = [r for r in digital if r["corner"] == "tt" and r["rc"] == rc
                  and r["traffic"] == mode and r["schedule"] == a["mode"]]
            assert int(d["timing_and_limits_ok"]) == 1 and float(d["payload_Gbps"]) == rate
            data = float(a["tx_data_mW"]) + float(a["rx_data_mW"])
            strobe = float(a["tx_clk_mW"]) + float(a["rx_clk_mW"])
            phy = float(a["active_mW"])
            assert abs(phy - data - strobe) < 1e-6
            logic = float(d["total_mW"])
            idle = float(d["clock_on_idle_mW"]) + float(a["parked_clock_mW"])
            gross = phy + logic
            results.append(dict(rc=rc, schedule=a["mode"], traffic=mode, path=a["path"],
                                verified_bits=27200, duration_ns=int(a["duration_ps"])/1000,
                                payload_Gbps=rate, data_IO_mW=data, strobe_IO_mW=strobe,
                                analog_mW=phy, digital_mW=logic, clocked_idle_mW=idle,
                                over_clocked_idle_mW=gross-idle, slice_mW=gross,
                                pJ_per_payload_bit=gross/rate,
                                inc_over_idle_pJ_bit=(gross-idle)/rate,
                                mW_per_data_lane_incl_clock=gross/8,
                                payload_512_GBs=rate*64/8,
                                projected_512_W=gross*64/1000,
                                projected_512_reader_mJ_per_4p25GB=34*gross/rate,
                                joint_delta_mW=float(a["C_minus_B_mW"]),
                                joint_delta_pJ_bit=float(a["C_minus_B_mW"])/rate))
    return results


def plot(rows):
    dark, grey = "#132E45", "#4A6173"
    colors = ["#395F9C", "#007B70", "#DA782F"]
    fig = plt.figure(figsize=(12, 6.15), facecolor="white")
    fig.text(.048, .91, "The removable reader exceeds the 1 W target at 512 lanes",
             color=dark, weight="bold", size=18)
    fig.text(.048, .85, "Typical 55 nm models    /    5.3125 Gbit/s per slice    /    64 copies    /    Reader only, before memory or inference",
             color=grey, size=11)
    ax = fig.add_axes([.225, .245, .585, .485])
    ax.set(xlim=(0, 21.2), ylim=(-.6, 4.0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe6e9")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="both", colors=dark, length=0, labelsize=11, pad=8)
    for edge in ax.spines.values():
        edge.set_visible(False)
    labels = []
    y = [3.25, 2.25, .95, -.05]
    for idx, (mode, path) in enumerate([("random", "B"), ("random", "C"),
                                        ("correlated", "B"), ("correlated", "C")]):
        r, = [x for x in rows if x["rc"] == "global" and x["schedule"] == "target"
              and x["traffic"] == mode and x["path"] == path]
        start = 0
        for j, (key, label) in enumerate([("digital_mW", "Digital endpoints"),
                                           ("data_IO_mW", "Data I/O"),
                                           ("strobe_IO_mW", "Forwarded clock I/O")]):
            value = r[key]
            ax.barh(y[idx], value, left=start, color=colors[j], height=.66,
                    label=label if idx == 0 else None)
            ax.text(start+value/2, y[idx], f"{value:.2f}", ha="center", va="center",
                    color="white", weight="bold", size=10.5)
            start += value
        ax.text(21.5, y[idx], f"{start:.2f} mW   ·   {r['projected_512_W']:.3f} W",
                va="center", color=dark, size=10.5, weight="bold")
        labels.append(("Random" if mode == "random" else "Correlated 4-bit") +
                      ("   /   Fixed" if path == "B" else "   /   Removable"))
    ax.set_yticks(y, labels=labels)
    ax.axvline(15.625, color=dark, ls=(0, (3, 3)), lw=1.4, zorder=0.8)
    ax.text(21.5, 4.48, "8 lanes        /     512 lanes", color=grey, size=10.4, va="center")
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, .985), frameon=False, ncol=3,
              fontsize=10, labelcolor=dark)
    ax.set_xlabel("Simulated power per eight-lane slice (mW)", color=grey, fontsize=11, labelpad=8)
    fig.text(.048, .061, "Dashed line at 15.625 mW allocates the entire watt to 64 readers. "
             "Each copy includes its own forwarded clock.", color=grey, fontsize=10.5)
    fig.savefig(BASE/"power.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    rows = combine()
    with (BASE/"combined.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k,v in row.items()})
    plot(rows)
