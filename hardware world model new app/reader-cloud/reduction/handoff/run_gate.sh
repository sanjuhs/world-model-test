#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base=$(CDPATH='' cd "$src/../.." && pwd)
iverilog -g2012 -Dfunctional -DPIPELINE -s three -o three three.sv stream.v reader.v gates.v "$PDK/ics55_LLSC_H7CR.v"
sh "$base/bridge-eco/check.sh" > checks.txt
for tag in random quantized quiet; do
    vvp three "+mode=$tag" +dump > "$tag.check"
done
sed -e 's/stream.sdc/bridge.sdc/' -e 's@tb/dut@three/cross_clock@g' "$base/stream/power.tcl" > clock.tcl
sed '/^foreach tag/i\
delete_clock [all_clocks]\
create_clock -name virtual -period 2.0\
set_input_delay -clock virtual 0 [get_ports {clk slow_clk}]\
set_input_transition 0.050 [get_ports {clk slow_clk}]
' clock.tcl > activity.tcl
for corner in ss tt ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    for kind in clock activity; do
        LIB="$1" "$OR_BIN" -threads 1 -no_init -exit "$kind.tcl" > "$kind.$corner.log" 2>&1
    done
    grep -E '^worst slack|^Total|^unannotated|VIOLATED' "activity.$corner.log"|head -11
done
