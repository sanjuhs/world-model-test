#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
python3 -B "$src/stripe.py"
iverilog -g2012 -DPIPELINE -s three -o three "$src/three.sv" "$src/bridge.v" "$src/stream.v" "$src/../digital/reader.v"
for mode in mixed random quantized; do
    for phase in 0 1 2; do
        vvp ./three "+mode=$mode" "+phase=$phase" > stripe.log || { cat stripe.log; exit 1; }
        grep '^PASS 3-way' stripe.log
    done
done
vvp ./three +mode=mixed +abort > stripe.log || { cat stripe.log; exit 1; }
grep '^PASS 3-way abort' stripe.log
