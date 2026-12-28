#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$1"
cp "$root/front.sv" "$root/tb.sv" .
iverilog -g2012 -Dfunctional -s tb -o gate tx/ss_opt.v rx/ss_opt.v front.sv tb.sv \
    "$READER_PDK/ics55_LLSC_H7CR.v" 2>compile.log
vvp ./gate +mode=stress
for pattern in random quantized; do
    for target in 0 1; do
        vvp ./gate "+mode=$pattern" "+target=$target" "+vcd=${pattern}_$target.raw"
    done
done
