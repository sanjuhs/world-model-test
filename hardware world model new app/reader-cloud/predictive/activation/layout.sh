#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
phys="$src/../physical"
export TOP=compact
export NETLIST="$PWD/mapped.v"
python3 -B "$src/map_controller.py"
python3 -B "$src/../split.py" compact
cp "$src/block.sdc" .
sed -e 's/stream 63/compact 40 stream 63/' "$phys/route.tcl" > route.tcl
cp "$phys/repair.tcl" .
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1 || { tail -14 route.log; exit 1; }
for CORNER in SS FF;do
    export CORNER
    "$OR_BIN" -threads 2 -no_init -exit repair.tcl > "fix$CORNER.log" 2>&1 || { tail -14 "fix$CORNER.log";exit 1; }
done
grep -E '^Design area|^worst slack' route.log fixSS.log fixFF.log
