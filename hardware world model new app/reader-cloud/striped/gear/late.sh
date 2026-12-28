#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
# Word changes at 14th active falling-edge drive point, 27 ns after take.
# This is an allowed by-construction trace. Retain first post-take drive as control.
sed 's/((cursor+15)\/16)/((cursor+2)\/16)/' "$src/tb.sv" > late.sv
iverilog -g2012 -Dfunctional -s tb -o late late.sv lane.sv ss_opt.v "$PDK/ics55_LLSC_H7CR.v"
for p in 138 163 196;do
    vvp late +p="$p" +mode=random +long > "$p.late" || { tail -6 "$p.late";exit 1; }
done
