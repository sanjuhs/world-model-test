#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
dump=""
if [ "$1" = gates ];then
    set -- -Dfunctional gates.v "$PDK/ics55_LLSC_H7CR.v"
    dump="+dump"
else
    set -- "$src/packer.v"
fi
iverilog -g2012 -s tb -o meter "$@" "$src/tb.sv"
for mode in test quiet random aligned late small zeros; do
   vvp ./meter "+mode=$mode" $dump > "$mode.check" || { cat "$mode.check"; exit 1; }
   grep '^PASS,' "$mode.check"
done
