#!/bin/sh
set -eu
iverilog -g2012 -Ptb.HALF="${HALF:-1000}" -Dfunctional -s tb -o gate tb.sv reader.v gates.v "$PDK/ics55_LLSC_H7CR.v"
for mode in random quantized quiet; do
    vvp ./gate "+mode=$mode" +dump > "$mode.vcdlog" || { cat "$mode.vcdlog"; exit 1; }
    grep 'VCD cycles=274' "$mode.vcdlog"
done
for corner in tt ss ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$corner.log" 2>&1
    grep -E 'worst slack|annotated|^vcd|^Total' "$corner.log"
done
for mode in random quantized quiet edge stall1 stall2 stall3 abort bad_scale silent_flip; do
    vvp ./gate "+mode=$mode" > "$mode.check" || { cat "$mode.check"; exit 1; }
    grep "^PASS $mode " "$mode.check"
done
