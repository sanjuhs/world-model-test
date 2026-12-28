# What it costs to collect ROM data inside a tile

[Cost cases](cost.csv) · [OpenROAD path sweep](paths.csv) · [Measured trace activity](activity.csv) · [Stripe replay](stripe.csv)

**Moving weights to a central transmitter per group is a material cost.** In the 8B, 56-group, P138 case even a straight, fully isolated wire estimate adds 639 mW at the rails. A specific regular tree adds 1.783 W dynamic and 10 mW static and fails a single 2 ns transfer stage. Distribution helps, but replicating the same transmitter at sixteen locations carries a steep contact penalty. These are design sensitivities, with no physical measurements or demonstrated whole-system timing.

## One selected transmitter per group

The [capacity](../storage-service/capacity.csv), [schedule cost](../cadence/cost.csv) and [ROM substitution](../storage-service/energy.csv) give 4.30761408 GB read per pass, 2.565 accepted tokens per pass and 152.95 tokens/s in this scenario. That is 2.055 Tb/s on average. Peak demand is 128 bits/2 ns per group or 3.584 Tb/s in aggregate. Every row holds this workload fixed and keeps the original 1.582 W conditional input, including external transport and the predictive player. New rail charges are divided by 0.90 for input power.

| Local TX sites/group | Data contacts | Direct mean mm | Direct wire rail W | Input with direct wire W | Tree dynamic rail W | Input with tree and tree leakage W | Tree TT / SS ns |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,792 | 5.369 | 0.639 | 2.291 | 1.783 | 3.574 | 5.143 / 9.372 |
| 4 | 7,168 | 2.684 | 0.319 | 1.936 | 0.893 | 2.585 | 2.663 / 4.869 |
| 16 | 28,672 | 1.342 | 0.160 | 1.759 | 0.436 | 2.077 | 1.356 / 2.488 |

These are alternatives. Do not add the direct charge to the tree. A set belongs to a single patch. Each patch terminates all 32 data lanes, with only one patch active per group. This assumes free switchover at the receiver and free inactive TX sites. Counts exclude clocks, power, grounds and control. Joining local transmitters back onto one physical contact bank would reintroduce long wires. The next section tests a different way of retaining 32 contacts.

### Direct wire comparison

The 263,088 [small ROMs](../storage-service/limits.csv) occupy 6,456.53 mm² before routing. A group has 783 sets of six banks. Assume equal contiguous square patches filled entirely by uniform data sources and a centered sink. For side L, every rectilinear route covers at least the absolute horizontal and vertical displacements. The mean minimum is L/4 in each axis. This is a geometric minimum **only for that source and sink model**. Arbitrary pin placement, different voltages, different metal and coding could change it. No shared inactive branches, muxes, driver losses or routing space are included.

The [ICsprout55 technology LEF](https://github.com/openecos-projects/icsprout55-pdk/tree/67fd9a90d631d7c6bacaf05307f252400e41a1c9) gives 0.13139 fF/µm horizontal MET5 and 0.19249 fF/µm vertical MET4 for 0.1 µm width, both 0.914 Ω/µm. Line capacitance per length equals area coefficient times width plus two edge terms. A supply charges C × V² on each rise. [Dense replay](model.py) puts one mask byte before 137 encoded 128-bit words per [frame](../reduction/fixed/prepare.py), concatenates 12 frames little endian, drops the last 12 bytes and closes the sequence cyclically. The random sample has 52,232 rises in 210,432 bits, or 0.248213. The quantized proxy has 0.242406, only 2.34% less. Stride three measures reuse at one bank pair. The merged path sees stride one.

### Regular tree experiment

Use a 32 × 32 grid, 404.486 µm pitch per six-bank site at 90% area occupancy inside populated sites, using square-equivalent area. The 56 groups reserve 9,382 mm² before disc packing losses. Empty sites keep their wiring in this sensitivity. The 12.94 mm square tiles, routing tracks, contacts and keepouts have no verified disc floorplan. Some rows in the cost table exceed even the full disc area. For the same 32 × 32 geometry, more groups also waste more sites.

Each pair of sites feeds a midpoint mux, merging along X then Y and doubling the pitches each round. A patch of n × n sites gives a selected path of (n − 1) pitches. This balanced tree backtracks relative to a direct route. It includes a leaf buffer, repeaters and two-input muxes at each merge. One active bit path represents 128 copies with inactive sibling data and select tied low. The central X8, 500 µm case has 10 muxes and 21 buffers along 12.539 mm. At 0.25 rises per bit the TT result is 0.731 pJ wire, 0.022 pJ other switched load and 0.121 pJ internal cell energy. All paths are rescaled by the random replay activity for the cost table. Leakage uses all tree cells and library average leakage, even at empty sites. It excludes extra TX replicas.

[OpenROAD script](characterize.py) uses the [pinned H7CR views](../../reader-prototype/digital/fetch_pdk.py) and embedded OpenSTA. Each segment uses a one-section π SPEF, nominal RC for all corners, 100 ps input transition and 5 fF terminal load. TT is 1.2 V, 25 °C, SS is 1.08 V, 125 °C and FF is 1.32 V, −40 °C. The base macro energy uses a separate 85 °C characterization. Power at 0.5 transitions per 2 ns beat is multiplied by 2 ns to get energy per read bit. An independent capacitance check verifies switching to within 0.3%. The path uses ideal input and output delays. SS misses in all X8 cases. X16 with sixteen sites reaches 1.743 ns SS, leaving just 257 ps for other timing costs. The ideal interval count is rounded-up path delay divided by 2 ns. It does not demonstrate pipeline closure.

The path starts **after** local three-pair selection. Additional macro Q loading, that selector, alignment, retiming registers, clock and address distribution, glitches, crossing vias, coupling, supply and process variation remain open. The [existing stage](../storage-service/README.md) reserves 6 ns for a macro return. A 2 ns launch cadence with a multistage tree requires additional read-ahead and a verified refill path. Power rows at the target cadence are conditional on such a redesign.

## Keep the contacts by striping each word

[Byte replay](stripe.py) stores the complete marker, including complemented mask, as generated by [TX](../reduction/fixed/reader.v). Each local port serves a consecutive slice every 2 ns. Stagger each stripe's reads by its port number modulo the number of slices supplied by one 64-bit read. This limits aggregate group reads to two per tick. Use an ideal 6 ns ROM return and another tick before consumption. The check exercised 153 frames, 21,114 reconstructed beats per case at P138, P163 and P196, including mask changes and bank crossings.

| Stripes | Contacts each | Banks enabled/group | Same bank spacing ns | First lead ns | Peak queue bytes/stripe | 8B/56 macro count |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 8 | 8 | 10 | 12 | 264,768 |
| 16 | 2 | 16 | 16 | 22 | 15 | 265,216 |

Both use 1,792 total data contacts and read 4.337077248 GB/pass. These rows verify byte order, capacity and service spacing only. They change active bank count, mask layout, clocking, local extraction and transmitter architecture. They cannot inherit the tree power table without redesign.

## Reproduce offline

Run `python3 -B model.py`, `python3 -B stripe.py` and `python3 -B verify.py` here. Python 3.12 with the saved numeric paths suffices. To refresh the 27 path cases first, set `PDK` to the external cached [preview kit](../../reader-prototype/digital/README.md), set `OR_BIN` to OpenROAD and run `python3 -B characterize.py`. Tested with OpenROAD `dcf36133a369abc8f3c5e5738cd4d82e4903c0e0`. The script checks the two LEF and three Liberty hashes locally and builds temporary netlists and parasitics outside the checkout.
