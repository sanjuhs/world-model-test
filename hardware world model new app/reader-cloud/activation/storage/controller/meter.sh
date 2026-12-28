#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
if [ "${1:-}" = rtl ]; then
    iverilog -g2012 -s meter -o meter "$here/meter.sv" feeder.v
    dump=""
else
    iverilog -g2012 -s meter -Dfunctional -o meter "$here/meter.sv" gates.v "$PDK"/ics55_LLSC_H7CR.v
    dump="+dump"
fi
for m in random small zeros quiet; do
    vvp ./meter "+mode=$m" $dump > "$m.check" || { tail -3 "$m.check"; exit 1; }
    grep '^PASS' "$m.check"
done
