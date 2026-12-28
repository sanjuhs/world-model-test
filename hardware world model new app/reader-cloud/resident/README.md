# One flash load, then repeated reads inside the player

[Player budgets](budget.csv) · [Reply deadlines](deadline.csv) · [Insertion energy](load.csv) · [Calculation](resident.py) · [Checks](test_resident.py)

**An ordinary flash cartridge could carry the model file. The player would still need a very fast weight store.** On insertion, copy the prepacked image once into the player, verify it and power down the cartridge. This could avoid new masks, dies and high-bandwidth removable contacts for every title. The reusable player must absorb the memory and control costs. A saving depends on the number of titles and the actual player premium. See the [earlier cartridge comparison](../../reader-14b/README.md) for examples. No device price, speed, energy or availability is assumed here.

For 8B at **153 tokens/s on average**, the 56-group player has only **110 mW at the memory rails** for reads, refresh, leakage, controller, alignment, checking, buffering and delivery to the retained bridge. That is **0.05355 pJ per bit** including all those functions. The schedule misses 150 tokens/s for 1,204 of 4,096 replies even with free memory. Meeting 150 on at least 99% of these replies with 64 groups requires less than **0.00993 pJ per bit** on random traffic. No replacement memory has been demonstrated at that price in energy.

## Could we use the 55 nm SRAM we already modeled?

[Screen of 96 cases](macro.csv) · [Public macro data](../activation/storage/views.md) · [Capacity and leakage code](macro.py) · [Checks](test_macro.py)

**Replicating these 4 KiB SRAM blocks to store all weights fails on size and standby.** At 56 groups, 138 cycles, the 256 × 128 macro needs 1,051,680 instances for 8B. That sums to 34,943 mm² of memory before wiring. At typical 1.20 V and 25 °C, read events cost 0.09398 pJ/bit, exceeding the 0.05355 pJ/bit mean allowance even with zero leakage. The library standby figure alone totals 2.075 W on the rails. At typical 85 °C the same arithmetic gives 18.23 W. Temperature here varies the weight SRAM alone.

This is a size and energy screen of one library. Keep the player and the unpaced 85% draft schedule fixed. Each group reads a 128-bit word every 2 ns at peak. Split across narrower ports and interleave two or three banks as required by the slowest tabulated read period for each shape. Round depth up to whole macros. The 56-group example needs 0.193 W average internal read power. Adding read events to the retained player gives 1.092 W at the input. Adding a standby floor over the whole decode gives 3.398 W. These figures exclude steering, clocks outside the macro, output loads, error correction, delivery, control, extra enabled leakage and initial loading. The initial write column counts only the internal write events once. There is no physically routed system, and neither DRAM nor a newer process can be priced from these SRAM figures. Regenerate with `python3 -B macro.py` and check with `python3 -B test_macro.py`.

## What if we deliver early replies more slowly?

[All 1,152 cases](pace.csv) · [Best thresholds by constraint](best.csv) · [Pacing calculation](pace.py) · [Checks](test_pace.py)

A second experiment allows a powered wait at the end of each early reply. **Waiting lowers average watts by spreading the load over more time. It spends extra joules.** The processor still issues reads in exactly the same bursts. At 48 groups / 163 cycles, 85% acceptance and 50 mW of extra memory standby, that wait averages 859 ms and costs **0.427 mJ more per token**. Use the unpaced section below for continuous decoding.

The table uses random traffic and a single sequence. The first two rows use a warm store with every memory cost included in the per-bit ceiling. Rows marked 50 mW + 0.1 J separately charge hypothetical store standby and one insertion. The ceiling then covers the **remaining** read and delivery costs. All values are strict upper limits for both overall average input under 1 W and at least 4,056 of 4,096 replies meeting speed and average power together.

| Target | Groups / period | Draft assumption | Standby and load | Paced tokens/s | Peak GB/s | Rail ceiling pJ/bit |
|---|---|---|---|---:|---:|---:|
| 100 | 48 / 163 | 85% | warm | 101.00 | 384 | 0.18454 |
| 150 | 64 / 138 | 85% | warm | 150.99 | 512 | 0.01480 |
| 100 | 48 / 163 | 85% | 50 mW + 0.1 J | 101.00 | 384 | 0.13983 |
| 100 | 48 / 163 | DFlash rates | 50 mW + 0.1 J | 100.99 | 384 | 0.11076 |
| 100 | 56 / 163 | EAGLE3 rates | 50 mW + 0.1 J | 101.00 | 448 | 0.08127 |
| 150 | 64 / 138 | 85% | 50 mW + 0.1 J | 150.99 | 512 | No room |

**How to test the 100-token/s candidate.** First measure the small draft's two acceptance rates and compute cost on the intended W4 model. Next replay the entire packed 4.31 GB layout through a real memory subsystem. At 48 / 163 the optimistic paced case requires 170 GB/s on average and 384 GB/s in bursts. Meter standby over the full reply. Charge dynamic memory and controller energy per delivered bit after subtracting that standby exactly once. Verify the other player rails and test the unpaced result as well. With the assumed 50 mW and 0.1 J, the unpaced 99% limit is 0.10428 pJ/bit. No commercial device is assumed to meet these numbers.

* At a hypothetical 0.100 pJ/read bit plus 50 mW and 0.1 J, the three paced 100-token/s rows give 0.866, 0.910 and 0.956 W average. Joint successes are 4,096, 4,085 and 3,777. The last misses the target despite its mean power. Both [published-rate substitutions](../acceptance/README.md) keep the optimistic cost of the 100M draft, which still needs validation.
* At 150 tokens/s, warm 64 / 138 with 0.025 pJ/bit would give 0.945 W but only 3,922 successes. Even allowing 9 bits on average per KV element and free private clock stops during attention, drafting and filling, the ceiling after 50 mW and 0.1 J is 0.01395 pJ/bit. This alternative needs separate quality, timing and energy checks. No 14B row clears both thresholds.
* Each window lasts the longer of actual decode and 512 / (target + 1) seconds. The extra token/s is a reserve for late trials. Wait energy includes the common rail and clocked idle logic, buffers, activation and ring, plus any separately priced memory standby. Load energy is already at the input. Insertion time, prefill and instantaneous power limits are outside the test. The 99% requirement is an empirical count on synthetic trials.
* The selection maximizes the smaller of the overall and joint energy ceilings while requiring aggregate speed. It tests both full issue and at most 85% of available issue slots. The 100-token/s examples allow for this reserve. The 150-token/s examples require full issue. The CSV retains infeasible rows with blank combined ceilings. Run `python3 -B pace.py` then `python3 -B test_pace.py` here to regenerate and verify.

## What the unpaced schedules require

The table uses random encoded traffic, warm starts and unmodified [integration schedules](../integration/README.md). The ideal input column assumes the entire replacement store and controller are free in energy and add no delay. The final column counts replies achieving the stated rate and strictly below 1 W under that idealization.

| Model | Groups / period | Mean tokens/s | Sustained / peak GB/s | Ideal input W | Mean rail limit pJ/bit | Deadline | Ideal joint hits / 4,096 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8B | 48 / 196 | 107.93 | 181 / 384 | 0.670 | 0.20479 | 100 | 3,939 |
| 8B | 48 / 163 | 121.61 | 204 / 384 | 0.730 | 0.14891 | 100 | 4,096 |
| 8B | 56 / 138 | 152.95 | 257 / 448 | 0.878 | 0.05355 | 150 | 2,892 |
| 8B | 64 / 138 | 170.54 | 286 / 512 | 0.974 | 0.01019 | 150 | 4,082 |
| 8B | 72 / 163 | 170.51 | 286 / 576 | 0.996 | 0.00169 | 150 | 4,082 |
| 8B | 84 / 196 | 172.75 | 290 / 672 | 1.029 | −0.01127 | 150 | 0 |
| 14B | 96 / 196 | 114.92 | 339 / 768 | 1.151 | −0.05019 | 100 | 0 |
| 14B | 96 / 138 | 140.52 | 415 / 768 | 1.348 | −0.09424 | 150 | 0 |

* **100 tokens/s.** At 48 / 163 the rail ceiling for 99% joint success is 0.14853 pJ/bit. Slowing to 48 / 196 gives a larger average power allowance with too many deadline misses.
* **150 tokens/s.** A hypothetical 0.050 pJ/bit path at 56 / 138 costs 0.992 W total input with no insertion charge. At 64 / 138 it costs 1.101 W. For correlated traffic the latter case's 99% ceiling improves to 0.01421 pJ/bit. All thresholds are conditional on the two-proposal 85% acceptance assumptions, averaging 2.565 tokens per pass.
* **14B.** The retained player exceeds 1 W in every tested schedule even with free weight storage. A negative limit is a deficit. It cannot be solved by changing storage alone.

The [dense stored layout](../storage-service/README.md) retains padding, scales, masks, trailers and line rounding. At 56 / 138 the cartridge supplies about 4.31 GB once. A 512-token reply reads about 0.86 TB inside the player. At 14B these amounts grow to 7.58 GB and 1.51 TB. KV, draft and working storage are additional. Peak assumes the original 16-byte issues every 2 ns per group. Sustained GB/s divides all bytes by all elapsed decode time. At 56 / 138, simply spreading each reply's reads over a 150-token/s deadline gives 252 GB/s on average and 281 GB/s at the 99th percentile. Neither replaces the 448 GB/s issue requirement without additional buffering and an independently validated schedule.

## Insertion energy and accounting

[One-time loading](load.csv) charges 0, 0.1, 0.5, 1 or 5 hypothetical input joules to a single 512-token reply. Include flash, host, verification and resident writes in this parameter. At 56 / 138 a 0.1 J load adds 0.195 mJ/token and reduces the mean allowance to 0.04047 pJ/bit. A 0.5 J load uses up the entire allowance even at zero read energy. Multiple replies after one insertion divide the charge accordingly. The decode time denominator stays fixed. Insertion latency and power during the load are separate unknowns. At 56 / 138 only 66 ms of mean time remains if insertion counts against the 150-token/s deadline.

[The substitution](resident.py) reads every individual time, pass count and rail energy from [balance.py](../integration/balance.py). It drops storage idle, wake, read, link switching, analog floor, forwarded clock and phase, and both endpoints exactly once. Arithmetic including the bridge, activation, ring, buffers, broadcast, draft, attention, KV and the 100 mW common rail remain. Keep all scheduled gaps. Only the separate pacing experiment adds an explicit wait after early replies.

For a reply of t milliseconds with retained energy E rail mJ, one load L input J and G Gbit reread, the 1 W ceiling is (0.90 × (t − 1,000L) − E) / G pJ/bit. Apply strict inequality. The mean ceiling uses summed energies and bits. [Deadline tables](deadline.csv) test every reply against both 100 and 150 tokens/s. The 99% ceiling is the 4,056th-highest positive bound among timely trials, blank when impossible. The 025, 050 and 100 columns try 0.025, 0.050 and 0.100 pJ/bit. These are hypothetical sensitivity inputs.

Run `python3 -B resident.py` and `python3 -B test_resident.py` with NumPy. Checks independently subtract the seven removed input-power columns, verify bandwidth and conversion units and test both sides of each 99% threshold.
