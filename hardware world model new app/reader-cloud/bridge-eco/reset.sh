#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/bridge-reset.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
if [ -n "${BRIDGE_GATES:-}" ]; then
    iverilog -g2012 -s reset_tb -Dfunctional -o check "$src/reset_tb.sv" "$BRIDGE_GATES" "$READER_PDK/ics55_LLSC_H7CR.v"
else
    iverilog -g2012 -s reset_tb -o check "$src/reset_tb.sv" "$src/bridge.v"
fi
echo "phase,first_fast_to_slow_ps,delay_cycles,first0,first1,first2,received,accepted_starts,idle_high,misordered,marker_errors,pass" > reset.csv
for phase in 0 1 2; do
    for delay in 0 1 2 3 4; do
        vvp ./check "+phase=$phase" "+delay=$delay" > case.log
        grep '^[012],' case.log >> reset.csv
    done
done
cat reset.csv
if [ "${EXPORT_RESET:-0}" = 1 ]; then
    cp reset.csv "$src/reset.csv"
else
    cmp reset.csv "$src/reset.csv"
fi
if [ -n "${FRAME_BUILD:-}" ]; then
    iverilog -g2012 -s framed_start -Dfunctional -o frame "$src/reset_tb.sv" "$FRAME_BUILD/tx/ss_opt.v" "$FRAME_BUILD/rx/ss_opt.v" "$READER_PDK/ics55_LLSC_H7CR.v"
else
    iverilog -g2012 -s framed_start -o frame "$src/reset_tb.sv" "$src/../digital/reader.v"
fi
for phase in 0 1 2; do
    vvp ./frame "+phase=$phase" > frame.log
    grep '^PASS framed' frame.log
done
