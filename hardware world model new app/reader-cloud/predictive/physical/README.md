# ASAP7 RVT timing and local connections

[Constraints](block.sdc) · [Placement](route.tcl) · [Corner repairs](repairs.csv) · [Timing](timing.csv) · [Ports](ports.csv) · [Input loads](inputs.csv) · [Wire check](handoff.csv)

**Shorter wires needed hold repair.** At 30 fF the fold and packer output paths missed fast-corner hold by 20.01 and 35.53 ps. An extra [delay repair](local.tcl) brought both above 15 ps. The revised four-block configuration passes the isolated timing screens and a first-order wire estimate. ASAP7 is a predictive platform. These results do not qualify a foundry process, validate a ROM macro or price an entire inference system.

## Configuration to carry forward

Use the 10 fF engine row in [timing.csv](timing.csv) and the three additional [local layouts](local_timing.csv). The packer here is the nine-fold, 72-word variant. See the separate [24-word 55 nm packer](../../direct/packing/README.md) for direct decode.

| Block | Load per pin | Area, µm² | Worst setup ps | Worst hold ps | Peak output transition ps |
|---|---|---:|---:|---:|---:|
| Bridge | 45 fF including abort | 536 | 513.2 | 21.52 | 123.8 |
| Stream engine | 10 fF | 1,336 | 1,180.5 | 18.98 | 233.3 |
| Fold | 30 fF for 60 data and valid, 5 fF otherwise | 601 | 1,824.4 | 15.07 | 81.1 |
| Packer | 30 fF | 2,158 | 1,833.8 | 15.34 | 111.5 |

The 6 ns clock runs continuously for static timing. The bridge also has a 2 ns clock and its slow rising edge is 1 ns later. Reported bridge arrivals are relative to that slow edge. All clocks have setup/hold uncertainty 50/20 ps. The three RVT views use TT 0.70 V at 25 °C, SS 0.63 V at 100 °C and FF 0.77 V at 0 °C. Calculations use 1 ps, 1 fF and 1 kΩ library units.

- The receiver drives the bridge in 200–1,050 ps with 25–250 ps transitions. The bridge drives each engine in 100–1,500 ps at 10–300 ps transition. Activation bytes arrive in 100–3,900 ps. The 10 fF engine request is latest at 2,319.5 ps. The activation controller itself is outside this run.
- Fold inputs arrive in 100–2,000 ps except commit, allowed to 2,600 ps. Transitions span 5–300 ps. The packer takes fold outputs in 200–2,500 ps at 10–250 ps transition. It has separate timing for the externally supplied start and wait count.
- [Local input loads](local_inputs.csv), [output ranges](local_ports.csv) and [FF hold repairs](local_repairs.csv) belong to the additional layouts. After repair their gate netlists differ from the large-load screens. Use the matching activity replay for power. The packer's downstream hop, the receiver, activation and storage are outside these four layouts.

## Failed screens and wire reach

The initial stress configuration used 100 fF for most outputs of the bridge, fold and packer, with 200 fF for abort and 5 fF engine outputs. [Load sweeps](loads.tcl) vary that configuration without moving cells. The stream's SS output rule checks fail at 20 fF. The fold and packer miss FF hold at 50 fF. At 300 ps incoming transition the packer has 63–64 internal slew violations. A 250 ps transition clears the internal violations but at 100 fF the SS packer output still reaches 337.84 ps. The archive distinguishes OpenSTA timing and pin checks (`sta_ok`) from a further 320 ps output-transition screen (`screen_ok`). The latter uses the lower standard cell transition limit.

[handoff.py](handoff.py) spends each characterized load on estimated receiving pins plus an external wire. It uses the platform's unmodified M4 and M7 layer RC. For peak sink capacitance C, total load T and per-length resistance r and capacitance c, the modeled length is (T − C) / c. Add the first moment τ = r × length × (T + C) / 2 to the latest pin arrival. Combine the output slew with ln(9) × τ in quadrature for a 10–90% transition estimate. Each bridge word feeds three engines and abort feeds nine. Count all sinks at the far end of one line as a stress case. Total load already includes that wire.

| Short profile | Equivalent M4 length, µm | M7 length, µm | Least late headroom ps | Least slew headroom ps |
|---|---:|---:|---:|---:|
| Bridge to engine | 169–215 | 185–236 | 964 | 52 |
| Engine to fold | 41–51 | 44–55 | 1,542 | 66 |
| Fold to packer | 76–144 | 83–158 | 1,830 | 123 |

Treating larger loads as wire can consume the apparent timing margin. The `lumped` comparison uses the 100/200 fF bridge, 10 fF engine, 100 fF fold and a 75 fF packer with 250 ps inputs. All 36 bridge and fold wire estimates exceed receiver slew limits. All 66 estimates pass for the `short` profile. These are length sensitivities. The minimum source arrival margin is 35.25 ps on the shorter profile. An actual lighter net can change the launch time. Hold needs rechecking with both clocks and extracted routing. The model excludes branching geometry, shielding, repeaters, crosstalk, vias, macro obstruction and inter-block skew.

## Reproduce

Use OpenROAD dcf3613 and the [pinned platform](../manifest.json). Prepare it with `python3 -B ../setup.py "$ASAP"` using an external absolute cache path. Run the [mapping](../map.py) and [fanout split](../split.py) for each block in a separate working directory under `$NET_ROOT`, defaulting to `$ASAP/net`. Each directory is named bridge, stream, fold or packer and contains mapped.v. Then run the following from this folder.

```sh
export ASAP NET_ROOT OR_BIN
sh run.sh
python3 -B test_physical.py
```

The Python test alone checks archived tables without a PDK. For one block, in an empty directory run `TOP=fold NETLIST="$NET_ROOT/fold/mapped.v" sh "$SRC/layout.sh"`, with SRC set to this directory. The original database, Verilog and constraints are opt.odb, gates.v and block.sdc. The additional short versions for bridge, fold and packer are under local/. Set TOP when loading either SDC. Restore the platform setRC.tcl and estimate global-route parasitics after reading the ODB. The [reduction script](reduce.py) takes the build root and [handoff.py](handoff.py) reads ASAP.

The platform tech LEF is the 201209 version in config.mk. Pin placement uses M4/M5, routing M2–M7 and clocks M4–M7. Layout includes placement, clock trees, global routing and timing repairs. Missing RC drivers are disconnected clock-balancing outputs. STA warns about conditional Liberty arcs originating at adder outputs. The library files were used unchanged. No detailed route, variation derates, power integrity analysis or signoff extraction is included.
