# The cost of clocking the cartridge

[Overview](../README.md) · [32-way storage](README.md) · [Clock tree](clock/README.md) · [All 468 cases](clocked.csv) · [Model](clock_budget.py) · [Checks](test_clocked.py) · [Load once from flash](../resident/README.md)

**This 55 nm cartridge and predictive player do not reach 1 W.** A 56-group player averages 152.95 tokens/s on one synthetic sequence at a time. With a continuously running source clock the estimate is **3.16–3.21 W**. Stopping it throughout attention and drafting gives **2.81–2.85 W** if restart and deskew are free. The fifth percentile is only 142.49 tokens/s. With 72 groups, 4,082 of 4,096 simulated replies clear 150 tokens/s at a projected 3.43–3.48 W continuously clocked. These estimates include inference and input conversion. They exclude prefill and use unverified assumptions about draft quality, memory service, power and physical integration.

![Input power broken down by function for four 8B reader sizes](power.png)

## Compare like-for-like schedules

All powers below use the nominal external clock layout. The endpoints retain the 0.60 mW phase allowance in the speculative path and 2 mW in the single-position 10 tokens/s reference. Each power range spans two correlated and random traffic cases. Those are switching scenarios, not confidence intervals.

| Model | Groups, P | Tokens/s | Source clock always on | Stop during draft and attention | Optimistic combined stops, random |
|---|---|---:|---:|---:|---:|
| 8B | 48, 196 | 107.93 | 2.50–2.53 W | 2.26–2.29 W | 2.19 W |
| 8B | 56, 138 | 152.95 | 3.16–3.21 W | 2.81–2.85 W | 2.69 W |
| 8B | 64, 163 | 154.93 | 3.39–3.44 W | 3.02–3.07 W | 2.89 W |
| 8B | 72, 163 | 170.51 | 3.43–3.48 W | 3.09–3.14 W | 2.95 W |
| 14B | 96, 196 | 114.92 | 4.71–4.77 W | 4.23–4.29 W | 4.03 W |
| 14B | 96, 138 | 140.52 | 5.17–5.24 W | 4.57–4.65 W | 4.31 W |

The 14B small-macro geometry requires 142% of the full disc. It is a load comparison. The other layouts still lack mechanical area and yield checks. A faster or denser node requires a characterized ROM, logic, link and wiring solution. No node scaling factor was applied. The 8B player example has 2,048 prefix tokens, 512 new tokens and an assumed 100M draft with 85% conditional acceptance for each of two proposals. Substituting only the first two [published ShareGPT position rates](../acceptance/README.md) gives 135–143 tokens/s at 56 groups and 3.21 W random. The published drafts are substantially larger.

The final column grants clean stops outside reader bursts, additional local processor clock stops, a 9-bit average KV representation and the ungated RX during service. It retains group clock leakage. No measured resume latency, deadline guarantee or model-quality verification accompanies these concessions.

## If 150 tokens/s is a minimum

The 56-group case averages 152.95 with the optimistic draft and misses 150 on 1,204 replies. To design around a minimum, choose **one fixed build** and keep it for all three [acceptance scenarios](../acceptance/README.md). Test the aggregate speed and count timely replies separately for each. The [selection](options.csv) minimizes the highest of the three mean input powers among 15 candidates, breaking ties by contact count. It uses random switching and continuous storage clocks.

| Required tokens/s | Timely replies required per scenario | Groups / period | Data contacts | Slowest reply tokens/s | Lowest aggregate tokens/s | Highest mean W |
|---|---|---|---:|---:|---:|---:|
| 100 | 4,096 | 48 / 138 | 1,536 | 100.45 | 118.97 | 2.815 |
| 100 with issue reserve | 4,096 | 56 / 163 | 1,792 | 103.53 | 122.60 | 3.062 |
| 125 | 4,096 | 72 / 163 | 2,304 | 127.67 | 151.02 | 3.489 |
| 150 | 4,056 | 84 / 163 | 2,688 | 144.34 | 170.61 | 3.980 |
| 150 | 4,096 | 84 / 138 | 2,688 | 158.21 | 186.89 | 4.166 |

At period 163, 138 / 163 = 84.66% of issue slots carry data. At 138 the schedule needs every slot. The first 84-group option clears 150 for 4,077 or more replies per scenario. Only the second clears it for every sampled reply. It needs 672 GB/s during bursts and leaves no issue reserve. The [45 individual rows](reply_floor.csv) include minimum and maximum reply-average power. No reply is below 1 W in this comparison. The worst reply in this table is a **512-token average** among these synthetic samples. It gives no guarantee about a future prompt or the delay of any one token. The two published-rate cases retain the small draft cost, so the results remain optimistic.

Run `python3 -B floors.py` and `python3 -B test_floors.py` to [recompute the trials](floors.py) and [check the selection](test_floors.py).

## Reconciling the 153 tokens/s estimate

The [striped calculation](README.md) gives 2.322 W on random data before transporting the source clock across the tile. Its local clocks already stop during attention and draft, leaving the gear active for 65.97% of elapsed time. Avoid billing local CTS twice.

- At 500 MHz a 192-site strip layout needs a modeled 87.19 mm of source clock wiring per 32-lane group. The [external tree](clock/choice.csv) takes 12.935 mW per running group at the rails. It includes the actual modeled local clock-input loads and excludes local clock circuits behind those pins.
- Clocking that tree constantly adds 804.8 mW at the input across 56 groups. Keeping the local gear clocks running over the same time adds another 77.9 mW. This yields 3.205 W or 20.96 mJ/token. At 150 tokens/s the 1 W limit permits 6.67 mJ/token.
- Matching the available attention and draft gaps instead adds 531.0 mW at the input and leaves local gear power unchanged, giving 2.853 W. Stopping at every burst boundary gives 2.768 W before any other changes. [Tests](test_clocked.py) check duty cycles independently against issue counts and target time.
- Even if all those long clock lines were free, the remaining 2.322 W still exceeds the limit. The [one-time flash option](../resident/README.md) can simplify the cartridge but leaves only 0.05355 pJ/bit on average for all resident weight storage and delivery at this cadence.

## The 10 tokens/s reference

The 320-wire direct 8B design hits every 100 ms deadline with serial cache and attention in the scheduler. The earlier 0.862 W projection reserved just 0.30 pJ/read bit for the complete cartridge path. The [detailed version](single.csv) has 1,024 sites per stripe, with 0.347 pJ/read bit on random data for collection alone. It needs 1.007 W before the external clock, 1.290 W with the full clock, or 1.172 W with free stops between bursts. On correlated traffic the latter two values are 1.272 and 1.155 W. The large tile incurs a projected 537 ps of differential delay for a 2% path length change. No lane alignment has been established. The 14B direct example at 20 groups and P=196 needs 2.23 W random continuously clocked and exceeds the disc area.

## What to test on the bench

A 32-wire group is the smallest unit that exercises the full modeled fanout. Replay the exact [offset words](offset.py) on a fixed connection first, then on a matched removable coupon. Capture the regulated input and all endpoint rails, active and quiet, with synchronized gating. Measure from the clock source through the farthest gear pin and the receive capture point. Check phase skew under temperature, contact pressure and misalignment. The nominal 192-site tree shows 90 ps of skew under 2% length variation. The [short link traces](link/README.md) do not establish that margin. A new [fast-corner check](link/fast/README.md) found a 39.99 ps miss against the initial timing contract. [Testing the digital receiver](link/aperture/README.md) gives candidate capture settings with 53–58 ps of residual margin. These still need physical alignment. Measure ROM read current, missing physical addressing and clock/control costs, retries, validated output tokens and the actual target/draft acceptance on the intended model pair before quoting a product power.

Run `python3 -B clock_budget.py` then `python3 -B plot.py` to refresh these outputs. Use `sh verify.sh` for the offline tests including the 32-lane RTL loopback. Full rebuild instructions are linked from the [underlying design](README.md).
