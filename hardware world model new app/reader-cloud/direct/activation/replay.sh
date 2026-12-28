#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
iverilog -g2012 -Dfunctional -s test -Ptest.NB="$1" -o sim "$src/tb.sv" gates.v \
    "$src/../../activation/storage/memory.sv" "$PDK/ics55_LLSC_H7CR.v"
for tag in quiet write sparse cycle repeat burst; do
    vvp sim "+mode=$tag" > "$tag.log" || { tail -4 "$tag.log";exit 1; }
    grep '^PASS,' "$tag.log"
    vvp sim "+mode=$tag" +meter > "$tag.check" || { tail -4 "$tag.check";exit 1; }
    grep '^WINDOW,' "$tag.check"
done
# Icarus collapses output [0:0] ceb to "ceb" in the one-bank VCD.
# Restore the bracketed pin name only. All samples and timestamps stay intact.
if [ "$1" = 1 ]; then
    for tag in quiet write sparse cycle repeat burst; do
        sed 's/ ceb \$end/ ceb[0] $end/' "$tag.vcd" > corrected.vcd
        mv corrected.vcd "$tag.vcd"
    done
fi
