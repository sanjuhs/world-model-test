# Evidence behind the changing estimates

[Current estimates](striped/clocked.md) · [Source and verification](verify.sh) · [Overview](README.md)

The table follows one design, a storage-only W4 disc feeding a 48-group reusable player with 1,536 data wires. It assumes an aggressive storage, link and computation budget plus 85% conditional draft acceptance. Each row represents a different set of costs or a different implementation. The values cannot be interpreted as measured gains on the same hardware.

| Change | 8B aggregate tokens/s | Projected input W | Evidence |
|---|---:|---:|---|
| Charge the draft state catch-up and frame padding | 112.73 | 0.890 | [Draft replay](restart.md) |
| Add selector, assumed SRAM costs and local writes | 112.73 | 0.987 | [Selector layout](activation/physical/README.md) |
| Limit the local fill to one 128-bit word per 6 ns and price each SRAM event | 108.33 | 0.938 | [Before packing and control](activation/storage/README.md) |
| Include a circular queue, bank mux, steering and 20 fF Q loads | 108.33 | 0.985 | [Gated waveforms](activation/storage/controller/README.md) |
| Add finite address logic, eleven banks, 112 fF Q and 0.20 pJ/bit-hop | 108.33 | 1.026 | [Eleven-bank result](activation/storage/issued/player.csv) |
| Assign input columns to groups, use one bank and 56 fF Q, same network fee | 108.33 | 0.986 | [Repaired one-bank design](activation/storage/issued/README.md) |
| Substitute 55 nm reader and small ROM event | 108.33 | 1.342–1.382 | [Comparison](activation/storage/issued/player.csv) |
| Also substitute 55 nm arithmetic and data handoff | 108.33 | 3.614–3.724 | [Replayed engine](stream/clocked/README.md) |

The 1 W requirement applies to the whole input. The last two substitutions retain optimistic assumptions elsewhere. The next table replaces the earlier 32-bit network surcharge and updates the cadence for the same replies.

| Updated 48-group case | 8B aggregate tokens/s | Projected input W | Evidence |
|---|---:|---:|---|
| Charge a 65-bit ring, single-port buffers and write-through activity at design goals | 107.96 | 0.996 | [Schedule and costs](reduction/README.md) |
| Replace reader and ROM prices | 107.95 | 1.353–1.392 | [Component substitutions](reduction/system_cost.csv) |
| Also replace the local arithmetic, reduction, serialization and bridge | 107.95 | 4.102–4.196 | [Loaded interfaces](reduction/join/README.md) |
| Grant clean local clock stops during gaps and filling | 107.95 | 3.783–3.877 | [Sensitivity](reduction/park.csv) |

The [fixed reader and gated handoff](reduction/handoff/README.md) subsequently replaced both digital framing charges and the bridge. At 48 groups, random activity saves 127.68 mW in the bridge, adds 64.76 mW in the reader, and adds 0.11 mW of mask storage and reads. Input drops from 4.196 to **4.133 W** before additional clock stops. At 72 groups the corresponding change is from 5.989 to **5.877 W**. The [full group gate replay](reduction/splice/README.md) checks logical operation. It cannot provide a full-system power measurement.

The [fused arithmetic engine](arithmetic/README.md) cuts the 48-group random case from 4.133 W to **3.523 W**. At 72 groups it cuts 5.877 W to **5.008 W**. The slow-corner test failed on broad input slews before six cells were resized. Both timing screens and the gate replay are archived. A second calculation rebuilds the energy and time from events for every reply. With 70% conditional acceptance, even the aggressive 48-group case falls to 92.47 tokens/s.

At 150 outputs/s, the energy limit is 6.67 mJ per output. The compact 72-group design projects 8.95 mJ per output at design goals, before several unresolved costs. It misses the 150 tokens/s threshold on part of the simulated reply population.

The next evidence needed includes a jointly routed network with an implemented calendar, data from a real trained draft and target, a sufficiently large KV store with a measured access and standby budget, wake and supply stability, and a jointly routed interface. The [cache experiment](cache-study/precision/README.md) describes a possible trade between precision and traffic. Nothing in these tests demonstrates a complete 28 nm ROM, a 7 or 12 nm player, or a reliable removable connector.

## Direct decode without proposals

[The one-position design](direct/README.md) adds a 24-word serializer, an activation controller with finite descriptors and a scheduled carry between groups. At 196 cycles and 8B the 256-wire version misses 10 tokens/s. With 384 data wires the input estimate is 0.883–0.898 W paced to ten. The 8B random case crosses 1 W at 6 mW per clock phase endpoint or a 4,096-token starting prefix. The 14B design still misses 1 W. This comparison has a separate cost basis from the high-rate three-position verifier.

## Clocked idle and the predictive player

At 152.56 tokens/s, holding idle RX registers [saves 35.3 mW](idle-reader/README.md) on the original 55 nm player at eight sinks per gate. The separate [ASAP7 simulation](predictive/README.md) remaps the bridge, arithmetic, folding and serializer. Its random activity estimate is 2.108 W with 55 nm reader and storage costs. With the aggressive reader and storage targets it is 1.441 W. At 48 groups the logic comes close to the 0.20 pJ/MAC active target but requires 1.579 mW/group while clocked idle. The revised 1.047 W result is above the system limit. A [load check](predictive/load_check.csv) confirms dynamic output units to within 0.87 nW.

## Faster scheduling, controller costs and acceptance

The [new cadence study](cadence/findings.md) retains release at slot 196, prices full drains and uses the [remapped digital endpoints](predictive/reader/README.md) with a [predictive controller](predictive/activation/README.md). At 48 groups and 107.93 tokens/s, replacing only the controller removes 57.2 mW from the earlier optimistic 1.047 W case. Using the component reader and ROM estimate yields 1.210 W on random traffic. At 56 groups and full occupancy, 152.95 tokens/s costs 1.565 W. [Published first-two-position rates](acceptance/README.md) bring the projected rate to 135–143 tokens/s at the same draft cost. Larger actual draft costs would need their own evaluation.

An [expanded activation transition check](arithmetic/tree/boundary.csv) preserves +60.5 ps setup after testing the 55 nm engine through 500 ps activation slew. The prior 300 ps input test alone did not cover the issued controller at its slow corner.

## Separating on-player attention from external issue

The [direct 10 tokens/s comparison](direct/README.md) now sweeps independent attention utilization. The original assumption of 137/P coupled the two rates. The [fixed 70% comparison](direct/compact.csv) clears all 512 serial deadlines on 10 groups at P=163 with a 1.50 ms worst margin and 0.862 W on random inputs. Nine groups miss six deadlines even with overlap. This variant assumes a 0.30 pJ/bit on-cartridge delivery cost. It is a low-speed reference and uses different costs from the three-position verifier.

## Count each transmission and include ROM service

The earlier gate-cost calculation used the wrong time conversion and missed the number of repeated trios. [Rechecking against every transmitted payload bit](cadence/test_cost.py) raises 56 groups at 152.95 tokens/s from 1.534 W to 1.565 W. This correction changes neither the schedules nor the hypothetical endpoint-price scenarios. Replacing the generic memory price and embedded retention with a [six-bank ROM schedule](storage-service/README.md) raises that estimate to 1.582 W. A central transmitter [wire sensitivity](distribution/README.md) brings it to 2.291 W even before mux and buffer costs, conditional on the specific full-swing floorplan. A [power supply experiment](storage-service/rail/README.md) also finds that the tested low-impedance path loses its voltage margin for a shorter read pulse at constant charge.

## Couple the voltage domains

The [integrated ledger](integration/README.md) now charges [level conversion](translation/README.md), raises the digital TX output load to 5 fF and uses fixed-frame encoded samples. At 152.95 tokens/s the revised random estimate is 1.597 W before ROM collection, 2.306 W including isolated full-rail wiring or 3.590 W with the specified tree. The tree misses timing. The rate still assumes 85% acceptance and full wire availability.

## Put a local transmitter beside each ROM stripe

The [striped design](striped/README.md) preserves the contact count, checks staggered 64-bit launches and replaces the central data tree with 32 smaller independent trees per group. At 152.95 tokens/s, random input drops from 3.590 W for the timing-failing central tree to 2.322 W before long clock wiring. The [external clock](striped/clocked.md) brings it to 3.205 W continuously clocked or 2.853 W with free stops during attention and drafting. Remaining uncertainties include clock skew, startup, power delivery, thermal behavior, draft accuracy and physical feasibility. At 10 tokens/s the 320-wire random case moves from 0.862 W on assumed cartridge costs to 1.290 W with modeled collection, transmitters and continuous distribution clock. The [resident storage comparison](resident/README.md) gives the required memory price if an inexpensive cartridge is read only at insertion.

## Check the minimum rate and the load-once option

The [fixed design search](striped/clocked.md#if-150-tokenss-is-a-minimum) replays 15 configurations under three acceptance profiles. With random switching the lowest worst-case mean input among designs clearing 100 tokens/s in every sampled reply is 2.815 W. For 150 it is 4.166 W. With 15% issue headroom no design clears 150 in every trial.

The [resident memory experiment](resident/README.md) compares 1,152 scenarios. Charging a hypothetical 50 mW of standby and one 0.1 J insertion, the 48-group 85% draft case needs less than 0.10428 pJ/read bit to meet 100 tokens/s and 1 W together on 99% of replies. Allowing a powered wait relaxes that to 0.13983 pJ/bit but spends an additional 0.427 mJ/token. The comparable 64-group 150-token/s case cannot pass at any positive read cost. These are targets for memory measurements.

The [55 nm SRAM comparison](resident/README.md#could-we-use-the-55-nm-sram-we-already-modeled) shows that simply copying the 8B image into the characterized 256 × 128 blocks would cost 2.075 W in standby alone at 25 °C for 56 groups.

## Test early arrivals

Four [fast-corner ngspice arrays](striped/link/fast/README.md) show that the 475 / 400 ps setting violates the old arrival limit by 39.99 ps despite decoding every tested bit. The [540 receiver timing cases](striped/link/aperture/README.md) support a 260–515 ps arrival window on the unchanged predictive layout. Calculated capture settings retain about 53–58 ps of margin for the tested traces. Lane alignment, clock recovery and physical timing remain open.
