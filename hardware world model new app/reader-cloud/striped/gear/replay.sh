#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
# Only exercise lane 0 in the shared ideal four-phase frontend.
sed 's/i<32/i<1/g' "$src/../../digital/front.sv" > lane.sv
cp ../vectors/*.hex ../vectors/*.gold .
if [ "$1" = rtl ];then
    set -- "$src/gear.v"
    dump=no
else
    set -- ss_opt.v "$PDK/ics55_LLSC_H7CR.v"
    dump=yes
fi
iverilog -g2012 -Dfunctional -s tb -o run "$src/tb.sv" lane.sv "$@" > compile.log 2>&1 || { head -12 compile.log;exit 1; }
vvp run +p=138 +mode=stress > stress.log || { tail -5 stress.log;exit 1; }
for p in 138 163 196;do
    for mode in quiet random quantized;do
        if [ "$p" != 138 ] && [ "$mode" = quiet ];then continue;fi
        key=${mode}_$p
        extra=+long
        if [ "$dump" = yes ];then extra=+dump=$key.vcd;fi
        vvp run +p="$p" +mode="$mode" "$extra" > "$key.log" || { tail -5 "$key.log";exit 1; }
        grep METER "$key.log"
    done
done
