#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
python3 -B "$here/vectors_in.py"
if [ -n "${GATES:-}" ]; then
    set -- "$GATES" "$PDK/ics55_LLSC_H7CR.v"
else
    set -- "$here/compact.v" "$here/../controller/ring.v" "$here/../../share.v"
fi
iverilog -g2012 -Dfunctional -s test_compact -o test "$here/test.sv" "$here/../memory.sv" "$@"
vvp ./test > results || { cat results; exit 1; }
cat results
echo 'result,trios,switch_at,pauses,cycles,macro_reads,vector_checks,stall_cycles,split_cycles' > replay.csv
grep '^PASS,' results >> replay.csv
if [ "${UPDATE:-0}" = 1 ]; then cp replay.csv "$here/replay.csv"; fi
cmp replay.csv "$here/replay.csv"
