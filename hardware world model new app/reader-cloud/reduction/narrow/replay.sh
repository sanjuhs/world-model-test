#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mode=
flag=
if [ "$1" = full ]; then mode=--full; flag=-DFULL; fi
python3 -B "$src/stimulus.py" $mode
if [ "$1" = shift_rtl ]; then flag=-DSHIFTBASE; fi
if [ "$1" = rtl ] || [ "$1" = shift_rtl ]; then
    set -- "$src/fold.v"
else
    set -- gates.v "$PDK/ics55_LLSC_H7CR.v"
fi
iverilog -g2012 -DPIPELINE -Dfunctional $flag -s tb -o sim "$src/tb.sv" \
    "$src/../../digital/reader.v" "$src/../../stream/stream.v" "$@"
for mode in $(tail -n +2 cases.csv | cut -d, -f1); do
    vvp ./sim "+mode=$mode" > "$mode.check" || { tail -5 "$mode.check"; exit 1; }
    grep '^PASS ' "$mode.check"
done
for mode in random quantized quiet varied; do
    vvp ./sim "+mode=$mode" +dump > "$mode.activity" || { tail -5 "$mode.activity"; exit 1; }
    grep '^ACTIVITY ' "$mode.activity"
done
