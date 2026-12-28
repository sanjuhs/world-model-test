#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$1"
# Only the two frame-terminal constants change in this optional variant.
sed 's/count==135/count==136/g' "$root/../reader.v" > frame.v
[ "$(grep -c 'count==136' frame.v)" = 2 ]
cp "$root/tb.sv" .
if [ "$2" = rtl ]; then
    iverilog -g2012 -s tb -o rtl frame.v "$root/guard.v" tb.sv
else
    iverilog -g2012 -Dfunctional -s tb -o gate frame.v ss_opt.v tb.sv "$READER_PDK/ics55_LLSC_H7CR.v"
fi
vvp "./$2" +mode=faults
for pattern in random quantized; do
    for target in 0 1; do
        vvp "./$2" "+mode=$pattern" "+target=$target" "+vcd=${pattern}_$target.raw"
    done
done
