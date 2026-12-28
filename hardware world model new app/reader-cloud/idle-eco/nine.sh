#!/bin/sh
# Reuse the same seeds and framing as both published 500 MHz testbenches.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$1"
sed -e 's/0:4999/0:8999/g' -e 's/0:679/0:1223/g' -e 's/<680/<1224/g' \
    -e 's/2048/4096/g' -e 's/685+/1233+/' -e 's/87040/156672/g' \
    -e 's/delivered!=1360/delivered!=2448/' -e 's/starts!=10/starts!=18/' \
    "$root/../digital/tb.sv" > base.sv
sed -e 's/m<5;/m<9;/' -e 's/2048/4096/g' -e 's/accepts!=10/accepts!=18/' \
    -e 's/words!=1360/words!=2448/' "$root/../digital/check/tb.sv" > check.sv
sed 's/count==135/count==136/g' "$root/../digital/reader.v" > frame.v
iverilog -g2012 -Dfunctional -s tb -o base tx/ss_opt.v rx/ss_opt.v base.sv \
    "$root/../digital/front.sv" "$READER_PDK/ics55_LLSC_H7CR.v"
iverilog -g2012 -Dfunctional -s tb -o check checker/ss_opt.v frame.v check.sv \
    "$READER_PDK/ics55_LLSC_H7CR.v"
for pattern in random quantized; do
    vvp ./base "+mode=$pattern" +target=1 "+vcd=$pattern.raw"
    vvp ./check "+mode=$pattern" +target=1 "+vcd=checker_$pattern.raw"
done
