"""Offline checks on the published simulation tables and decision points."""
import math
import unittest
from collections import defaultdict
from statistics import mean

import alignment
import alternatives
import budget
import speed


def data(name):
    return budget.read(speed.DEST/(name + ".csv"))


def select(name, **keys):
    found = [r for r in data(name) if all(r[k] == str(v) for k,v in keys.items())]
    assert len(found)==1,(name,keys,len(found))
    return found[0]


class Study(unittest.TestCase):
    def test_accounting(self):
        rows = data("system")
        self.assertEqual(len(rows), len(budget.at_10())*6)
        for r in rows + data("disjoint"):
            self.assertEqual(int(r["clocks"])*int(r["lanes_per_clock"]),512)
            parts = ("analog_data_W","analog_clk_W","digital_W","dense_W","attention_W",
                     "ROM_W","KV_W","misc_W","common_W","buffers_W")
            base = sum(float(r[k]) for k in parts)
            self.assertAlmostEqual(base,float(r["rails_W"]))
            self.assertAlmostEqual((base+.05)/.9,float(r["scenario_input_W"]))
            self.assertAlmostEqual(.9-base,float(r["max_other_rail_W_for_1W"]))
            self.assertEqual(int(r["logic_checks"]), int(int(r["lanes_per_clock"])!=64))
            self.assertEqual(int(r["below_1p08"]), int(float(r["IO_V"])<1.08))

    def test_one_watt_near_miss(self):
        s = dict(lanes_per_clock=32,design="light_reduced",IO_V=1.08,
                 macro="256x128",buffer_pairs=1)
        for traffic,watts in (("random",1.07671221),("correlated",.99766688)):
            r = select("system", traffic=traffic, **s)
            self.assertAlmostEqual(float(r["scenario_input_W"]),watts,places=6)
            self.assertGreater(watts + float(r["extra_if_bubbles_toggle_W"])/.9,1)
            self.assertLess(abs(watts-float(select("disjoint",traffic=traffic,**s)["scenario_input_W"])),.01)

    def test_scale_activity(self):
        r=select("scale_stress", lanes=32,design="light_reduced",IO_V=1.08,
                 macro="256x128",buffer_pairs=1)
        self.assertAlmostEqual(float(r["mixed_input_W"]),1.00210874,places=6)
        self.assertLess(float(r["baseline_W"]),1)
        self.assertGreater(float(r["bubbles_active_input_W"]),1)

    def test_alignment(self):
        x = select("alignment", lanes=32, V_IO=1.08,simulated_skew_ps=200,ideal_extra_clock_delay_ps=0)
        self.assertAlmostEqual(float(x["rx_setup_screen_ps"]),-6.9931,places=3)
        self.assertEqual(len(alignment.rows()),len(data("alignment")))
        self.assertTrue(all(float(r["rx_setup_screen_ps"]) < 0 for r in data("alignment")
                            if r["covers_TX_spread"]=="1" and r["ideal_extra_clock_delay_ps"]=="0"))

    def test_rates(self):
        r = select("requirements", context=2048,target_tps=150)
        self.assertAlmostEqual(float(r["weights_GBs"]),637.5)
        self.assertAlmostEqual(float(r["fp16_KV_GBs"]),40.2849792)
        self.assertEqual(int(r["lanes_at_1G"]),6375)
        self.assertLess(float(select("direct",profile="original",raw_Gbps=1)["sustained_tps"]),12.05)
        for r in data("throttled"):
            self.assertGreater(float(r["p95_rate"]),10)
        self.assertEqual(len(data("resident")),1248)
        for r in data("resident"):
            low = max(1000*float(r["weight_GB"])/float(r["effective_memory_GBs"]),
                      8000*float(r["active_fraction"])/float(r["effective_GMACs"]))
            low += max(float(r["KV_ms"]),float(r["attention_ms"]))+96*float(r["barrier_us"])/1000
            self.assertGreaterEqual(float(r["mean_ms"]), low)
            self.assertAlmostEqual(float(r["p95_rate"]),1000/float(r["p95_ms"]))
        run = speed.resident(speed.Player(),(768,1024),(2048,3072))
        self.assertAlmostEqual(run[0]["sustained_tps"],157.03725,places=4)
        self.assertAlmostEqual(run[-1]["sustained_tps"],208.2648,delta=.001)

    def test_frontier(self):
        all_points = data("resident")
        for r in data("frontier"):
            target = int(r["target_tps"])
            self.assertGreaterEqual(float(r["p95_rate"]),target)
            my_pair = (int(r["effective_memory_GBs"]),int(r["peak_GMACs"]))
            for b in all_points:
                if b["context"]!=r["context"] or b["name"]!=r["name"] or float(b["p95_rate"])<target:
                    continue
                pair = (int(b["effective_memory_GBs"]), int(b["peak_GMACs"]))
                self.assertFalse(pair!=my_pair and pair[0]<=my_pair[0] and pair[1]<=my_pair[1])

    def test_speculation_and_fifo(self):
        for r in data("speculative"):
            k = int(r["proposals"])
            p = float(r["conditional_accept"])
            N = (1-p**(k+1))/(1-p)
            self.assertAlmostEqual(float(r["mean_tps"]),1000*N/float(r["round_ms"]))
        for r in data("fifo"):
            self.assertLessEqual(int(r["p99_peak_frames"]),int(r["max_frames"]))
            self.assertEqual(int(r["max_bytes"]),512*int(r["max_frames"]))
        self.assertEqual([str(r["max_frames"]) for r in alternatives.stream(20000)],
                         [r["max_frames"] for r in data("fifo")])

    def test_fast_power(self):
        p = select("fast_power",context=2048,traffic="random",target_tps=150,memory_pJ_bit=4.5)
        self.assertAlmostEqual(float(p["memory_W"]), (637.5+40.2849792)*8*4.5/1000)
        self.assertAlmostEqual(float(p["subtotal_W"]),25.873998,places=5)

    def test_bench(self):
        rows=budget.read(speed.HERE/"local/metal.csv")
        self.assertEqual(len(rows),9)
        by_config = defaultdict(list)
        for r in rows:
            self.assertEqual(int(r["model_n_params"]),8030261248)
            self.assertEqual(int(r["n_gen"]),128)
            self.assertTrue(math.isclose(float(r["tps"]),128e9/int(r["ns"])))
            by_config[r["n_depth"],r["type_k"],r["avg_ts"]].append(float(r["tps"]))
        for (_,_,avg),x in by_config.items():
            self.assertEqual(len(x),3)
            self.assertAlmostEqual(float(avg),mean(x),places=5)


if __name__=="__main__":
    unittest.main()
