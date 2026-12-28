#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
ref=$src/../../stream
iverilog -g2012 -Ptb.HALF=3000 -Dfunctional -s tb -o gate tb.sv reader.v gates.v "$PDK/ics55_LLSC_H7CR.v"
for m in random quantized quiet;do
    vvp ./gate "+mode=$m" +dump > "$m.vcdlog" || { tail -5 "$m.vcdlog";exit 1; }
    grep 'VCD cycles=274' "$m.vcdlog"
done
sed -e 's/^report_parasitic_annotation$/report_parasitic_annotation -report_unannotated/'     -e '/^foreach tag/i\
delete_clock [all_clocks]\
create_clock -name virtual -period 6.0\
set_input_delay -clock virtual 0 [get_ports clk]\
set_input_transition 0.050 [get_ports clk]
' "$ref/power.tcl" > meter.tcl
(
    for c in tt ss ff;do
        set -- "$PDK"/liberty/*_${c}_*lib
        LIB="$1" "$OR_BIN" -threads 1 -no_init -exit meter.tcl > "$c.log" 2>&1 || { tail -8 "$c.log";exit 1; }
    done
    sh "$ref/clocked/screen.sh"
) &
power=$!
for m in random quantized quiet edge stall1 stall2 stall3 abort bad_scale silent_flip;do
    vvp ./gate "+mode=$m" > "$m.check" || { tail -5 "$m.check";exit 1; }
    grep "^PASS $m " "$m.check"
done
wait "$power"
