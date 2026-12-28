#!/bin/sh
# Run from the repaired build directory for a gate replay.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
w=$1
impl=$2
case "$impl" in
    prefix) set -- -DPREFIX "$src/hop.v"; dump="" ;;
    base) set -- "$src/hop.v"; dump="" ;;
    gates) set -- -DGATES -Dfunctional gates.v "$PDK/ics55_LLSC_H7CR.v"; dump="+dump" ;;
    *) exit 2 ;;
esac
iverilog -g2012 -s meter -Pmeter.W="$w" -o meter "$@" "$src/meter.sv"
for mode in quiet merge inject bypass quarter small; do
   vvp ./meter "+mode=$mode" $dump > "$mode.check" || { cat "$mode.check"; exit 1; }
   grep '^PASS,' "$mode.check"
done
