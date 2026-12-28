#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$src/../stream"
work="$1"
cd "$work"
cp "$src/$2.v" bridge.v
python3 -B "$prev/stripe.py"
cp "$src/../digital/reader.v" "$prev/three.sv" "$prev/stream.v" "$prev/bridge.sdc" .
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
sed 's/stream/bridge/g' "$prev/synth.ys" > synth.ys
sed -e 's/stream/bridge/g' -e 's/300 300/185 185/' -e 's/296 296.8/181 180.6/' -e 's/repair_design$/repair_design -slew_margin 50 -cap_margin 28/' "$prev/route.tcl" > route.tcl
sed -e 's/stream/bridge/g' -e 's@tb/dut@three/cross_clock@g' "$prev/power.tcl" > power.tcl
yosys -s synth.ys > synth.log 2>&1
sed 's/ signed \[/ [/g' mapped.v > synth.v
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1
tail -5 route.log
mkdir ss_repair
cp *.v *.sv *.act *.expected *.rom power.tcl bridge.sdc ss_repair/
cd ss_repair
sed 's/stream.sdc/bridge.sdc/' "$prev/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit repair.tcl > repair.log 2>&1
grep -E '^worst slack|^Design area' repair.log
cd "$work"
for d in ss_repair .; do
    cd "$work/$d"
    iverilog -g2012 -Dfunctional -DPIPELINE -s three -o three three.sv stream.v reader.v gates.v "$PDK/ics55_LLSC_H7CR.v"
    for mode in random quantized quiet; do
        vvp ./three "+mode=$mode" +dump > "$mode.check" || { cat "$mode.check"; exit 1; }
        grep '^PASS 3-way' "$mode.check"
    done
    for corner in tt ss ff; do
        set -- "$PDK"/liberty/*_${corner}_*lib
        LIB="$1" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$corner.log" 2>&1
        grep -E '^worst slack|^Total|^unannotated' "$corner.log"
    done
done
