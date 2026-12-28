#!/bin/sh
set -eu
a=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
python3 -B "$a/generate.py"
iverilog -g2012 -Dfunctional -DPIPELINE -DMETER -s replay -o tb "$a/replay.sv" gates.v \
    "$a/../bridge-eco/bridge.v" "$a/../stream/stream.v" "$a/../digital/reader.v" "$PDK/ics55_LLSC_H7CR.v"
for mode in random quantized quiet; do
    vvp tb "+mode=$mode" +phase=0 +meter > "$mode.meter" || { cat "$mode.meter"; exit 1; }
    grep '^METER' "$mode.meter"
done
head -1 "$a/results.csv" > gate.csv
for mode in random quantized mixed escapes; do
    for phase in 0 1 2; do
        vvp tb "+mode=$mode" "+phase=$phase" > log || { cat log; exit 1; }
        grep '^OK,' log >> gate.csv
    done
done
cmp gate.csv "$a/results.csv"
