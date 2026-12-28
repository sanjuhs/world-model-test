"""Screen RX setup by combining independently observed analog and digital extrema."""
import re

from budget import HERE, read, save


def rows():
    sweep = read(HERE/"analog/late.csv")
    sweep.extend(r for r in read(HERE/"analog/results.csv")
                 if r["design"]=="light_reduced" and r["path"]=="C" and r["traffic"]=="random"
                 and int(r["lanes"]) in (16,32,64) and float(r["swing_V"]) >= 1.08)
    out = []
    for case in sweep:
        n = int(case["lanes"])
        report = (HERE / f"digital/logs/io_{n}.log").read_text()
        tx,rx = report.split("LATEST_NS 0.600")
        d,c = tx.split("OUTPUT tx_clk")
        arrivals = lambda block: [1000*float(v) for v in re.findall(
            r"^\s+([.0-9]+)\s+data arrival time",block,flags=re.M)]
        spread = max(arrivals(d)) - min(arrivals(c))
        setup = [1000*float(v) for v in re.findall(r"^\s+([-.0-9]+)\s+slack",rx,flags=re.M)][1::2]
        # Check linearity in the logs for the worst receiver input path.
        assert all(abs(m - (setup[0] - t + 600)) < .01 for m,t in zip(setup,(600,687,800,900)))
        lead = float(case["rx_data_before_ps"])
        required = 400 - setup[0]
        for delay in (0,50,100):
            out.append(dict(lanes=n, V_IO=case["swing_V"], TT_digital_V=1.2,
                            digital_TX_spread_ps=spread, simulated_skew_ps=case["launch_skew_ps"],
                            covers_TX_spread=int(float(case["launch_skew_ps"])>=spread),
                            lead_ps=lead, required_lead_ps=required, ideal_extra_clock_delay_ps=delay,
                            rx_setup_screen_ps=lead-required+delay,
                            residual_data_after_ps=float(case["rx_data_after_ps"])-delay))
    return out


if __name__ == "__main__":
    save("alignment.csv", rows())
