"""Activation starvation over sustained frames. Seeded Bernoulli and exact schedules."""
import csv
import random
import statistics

NFRAMES = 128
NTRIALS = 128


def trial(seed, gap=0, burst=0, probability=0, start=8):
    """Return completed frames before overflow, and maximum queue occupancy.

    The activation consumer cannot take weights when unavailable. A metadata
    beat still retires. The source cannot pause until the frame boundary.
    """
    rng = random.Random(seed)
    peak = count = 0
    for frame in range(NFRAMES):
        for k in range(137+gap):
            depth = count + int(k < 136)
            if not depth:
                continue
            # Count = arrivals minus consumed words before this cycle. Every
            # frame has exactly eight groups of seventeen words.
            meta = (min(k,136)-count)%17 == 0
            blocked = (start <= k < start+burst) or (probability and rng.random()<probability)
            count = depth if blocked and not meta else depth-1
            if count>2:
                return frame, peak
            peak = max(peak,count)
    return NFRAMES, peak


def sweep():
    tests = [(0,0,0), (0,1,0), (0,2,0), (1,2,0), (4,3,0)]
    tests += [(gap,0,p) for p in (.0001, .001, .005, .01) for gap in (0,2)]
    for gap,burst,p in tests:
        trials = NTRIALS if p else 1
        outcomes = [trial(6280+j, gap, burst, p) for j in range(trials)]
        failed = sum(f < NFRAMES for f,_ in outcomes)
        yield dict(extra_gap=gap, stall_burst=burst, stall_probability=p,
                   trials=trials, frames_per_trial=NFRAMES, overflow_trials=failed,
                   median_full_input_frames=statistics.median(f for f,_ in outcomes),
                   max_skid=max(q for _,q in outcomes),
                   no_retry_GMAC_s_500MHz=round(4096*.5/(137+gap),9) if not failed else "")


if __name__ == "__main__":
    rows = list(sweep())
    with open("stress.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
