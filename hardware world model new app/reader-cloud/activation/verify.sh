#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/share.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
python3 -B "$src/generate.py"
iverilog -g2012 -DPIPELINE -s replay -o replay "$src/replay.sv" "$src/share.v" \
   "$src/../bridge-eco/bridge.v" "$src/../stream/stream.v" "$src/../digital/reader.v"
echo 'status,traffic,phase,wire_cycles,reads_96b,conflict_cycles,wrong_unbuffered_vectors,results' > results.csv
for mode in random quantized mixed escapes; do
    for phase in 0 1 2; do
        vvp ./replay "+mode=$mode" "+phase=$phase" > log || { cat log; exit 1; }
        grep '^OK,' log >> results.csv
    done
done
iverilog -g2012 -s fault_tb -o fault "$src/replay.sv" "$src/share.v"
vvp ./fault
if [ "${1:-}" = "--save" ]; then
    cp results.csv "$src/results.csv"
fi
cmp results.csv "$src/results.csv"
cat results.csv
