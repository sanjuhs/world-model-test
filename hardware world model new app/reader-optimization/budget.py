"""Join power at a common *average* payload, never a claim of timing closure."""
import csv
from pathlib import Path

from speed import BASE, DEST, HERE, decode, save

OLD = HERE.parent / "reader-prototype"
TPS = 10
BITS = 34 * TPS  # Gbit/s, weight data and scale metadata
EFF = .90
OTHER_W = .050
ENGINE_GMACS = 2.
MACS = 8.
E = decode.Energy()


def read(file):
    with Path(file).open() as f:
        return list(csv.DictReader(f))


def dot(traffic, n, tps, busy_eff=1.):
    # Simulated active and held-input idle readings include local clocks.
    active = MACS * tps / (ENGINE_GMACS * busy_eff)
    assert active <= n
    tt = {r["traffic"]: float(r["total_mW"]) for r in read(HERE/"compute/results/power.csv")
          if r["corner"] == "tt" and r["timing_ok"] == "1"}
    return (active*tt[traffic] + (n-active)*tt["idle"])/1000


def inference(pattern):
    x = decode.workload(BASE)
    # The ROM term ends at the reader input. The KV term covers reads + one append.
    # The arithmetic block replaces the old dense pJ/MAC assumption, not attention.
    return dict(dense_W=dot(pattern, 128, TPS), attention_W=x["attention_GMAC"]*TPS*E.mac_pJ*.001,
                ROM_W=BITS*E.rom_pJ_bit*.001, KV_W=x["kv_GB"]*8*TPS*E.kv_pJ_bit*.001,
                misc_W=8*TPS*E.misc_mJ_B*.001, common_W=E.common_W)


def at_10(disjoint=False):
    digital = {(int(r["lanes"]), r["traffic"]): r for r in read(HERE/"digital/results.csv")
               if r["corner"] == "tt"}
    eight = {r["traffic"]: r for r in read(OLD/"digital/results/power.csv")
             if r["corner"] == "tt" and r["schedule"] == "target" and r["rc"] == "global"}
    rows = []
    for r in read(HERE/("analog/confirmation.csv" if disjoint else "analog/results.csv")):
        if bool(int(r["disjoint"])) != disjoint:
            continue
        if r["path"] != "C" or r["guard_pass"] != "1":
            continue
        n, voltage, traffic = int(r["lanes"]), float(r["swing_V"]), r["traffic"]
        groups = 512 // n
        pattern = "correlated" if traffic == "quantized" else "random"
        if n == 8:
            d = eight[pattern]
            checks = int(d["timing_and_limits_ok"])
        else:
            d = digital[n, traffic]
            checks = int(min(float(d["setup_ns"]),float(d["hold_ns"])) >= 0 and not int(d["violations"]))
        if abs(float(d["payload_Gbps"])*groups - BITS) > .00001:
            raise ValueError("Digital replay does not match the required payload")
        if abs(float(r["target_Gbps"])*groups - BITS) > .00001:
            raise ValueError("Analog duty does not match the required payload")
        analog = float(r["target_mW"])*groups/1000
        strobe = (float(r["rx_clk_mW"])+float(r["tx_clk_mW"]))*groups/1000
        logic = float(d["total_mW"])*groups/1000
        terms = inference(pattern)
        subtotal = sum(terms.values())+analog+logic
        # Headroom after a hypothetical converter and explicit reserve.
        # SRAM receives the full bit stream once and the engines read it once.
        headroom = EFF - subtotal - OTHER_W
        rows.append(dict(design=r["design"], traffic=pattern, lanes_per_clock=n, clocks=groups,
                         IO_V=voltage, digital_TT_V=1.2, below_1p08=r["extrapolated_voltage"],
                         logic_checks=checks, separate_supplies=int(voltage != 1.2),
                         analog_data_W=analog-strobe, analog_clk_W=strobe, digital_W=logic,
                         reader_W=analog+logic, **terms, pre_buffer_W=subtotal,
                         pre_buffer_mJ_token=1000*subtotal/TPS,
                         remaining_W_at_rails=1-subtotal,
                         remaining_W_with_loss_and_reserve=headroom,
                         max_pJ_per_buffer_access_with_loss_and_reserve=headroom*1000/(2*BITS),
                         extra_if_bubbles_toggle_W=dot(pattern,128,TPS,.7)-terms["dense_W"]))
    return rows


def sensitivity(rows):
    table = []
    for r in rows:
        for buffer_pJ in (0., .05, .1, .2, .3, .5, 1.):
            for efficiency, other in ((1., 0.), (EFF, OTHER_W)):
                w = buffer_pJ*2*BITS/1000
                total = (r["pre_buffer_W"] + w + other)/efficiency
                table.append({**r, "buffer_pJ_per_access_bit": buffer_pJ, "buffer_W": w,
                              "reserve_W":other, "supply_efficiency":efficiency,
                              "estimated_input_W":total, "mJ_per_token":1000*total/TPS})
    return table


def system(rows):
    out = []
    for r in rows:
        for m in read(HERE/"buffer/estimates.csv"):
            for copies in (1,2):
                mem = float(m["total_mW"])*copies/1000
                rails = r["pre_buffer_W"] + mem
                w = (rails+OTHER_W)/EFF
                out.append({**r, "macro":m["macro"], "buffer_pairs":copies, "buffers_W":mem,
                            "rails_W":rails, "reserve_W":OTHER_W, "supply_efficiency":EFF,
                            "scenario_input_W":w, "mJ_token":1000*w/TPS,
                            "max_other_rail_W_for_1W":EFF-rails})
    return out


def scale_stress(table):
    # 16 of 272 bits are scale metadata. Perturb only the gross reader.
    # This linear mixture does not model boundary transitions.
    key = lambda r: (r["design"],r["lanes_per_clock"],r["IO_V"],r["macro"],r["buffer_pairs"])
    rand = {key(r):r for r in table if r["traffic"]=="random"}
    rows = []
    for r in table:
        if r["traffic"]!="correlated" or key(r) not in rand:
            continue
        add = (rand[key(r)]["reader_W"]-r["reader_W"])/17
        rows.append(dict(design=r["design"],lanes=r["lanes_per_clock"],IO_V=r["IO_V"],
                         macro=r["macro"],buffer_pairs=r["buffer_pairs"],
                         baseline_W=r["scenario_input_W"],scale_mix_extra_rail_W=add,
                         mixed_input_W=r["scenario_input_W"]+add/EFF,
                         bubbles_active_input_W=r["scenario_input_W"]+r["extra_if_bubbles_toggle_W"]/EFF))
    return rows


def fast():
    """Illustrate a memory-side trade, never combine this with the streaming reader."""
    out = []
    for r in read(DEST/"frontier.csv"):
        if r["name"] != "W4":
            continue
        rate = int(r["target_tps"])
        n = int(int(r["peak_GMACs"])/ENGINE_GMACS)
        for traffic in ("random","correlated"):
            for cost in (.1, .3, 1., 4.5):
                bits = 8*(float(r["weight_GB"])+float(r["KV_GB"]))
                terms = dict(memory_W=bits*cost*rate/1000,
                             dot_W=dot(traffic,n,rate),
                             attention_W=float(r["attn_GMAC"])*E.mac_pJ*rate/1000,
                             misc_W=8*E.misc_mJ_B*rate/1000, common_W=E.common_W)
                subtotal = sum(terms.values())
                out.append(dict(context=r["context"], target_tps=rate, traffic=traffic,
                                memory_GBs=r["effective_memory_GBs"], peak_GMACs=r["peak_GMACs"],
                                memory_pJ_bit=cost, engines=n, **terms, subtotal_W=subtotal,
                                subtotal_mJ_token=1000*subtotal/rate))
    return out


if __name__ == "__main__":
    main = at_10()
    save("streaming.csv",main)
    save("sensitivity.csv",sensitivity(main))
    table = system(main)
    save("system.csv",table)
    save("scale_stress.csv",scale_stress(table))
    save("disjoint.csv",system(at_10(disjoint=True)))
    save("fast_power.csv",fast())
    for x in main:
        if x["IO_V"] >= 1.08:
            print(x["design"],x["traffic"],x["lanes_per_clock"],x["IO_V"],x["logic_checks"],
                  *(round(x[k],4) for k in ("reader_W","pre_buffer_W","remaining_W_with_loss_and_reserve")))
