#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/loads.tcl" .
case "$TOP" in
    stream) loads='10 20 30';;
    bridge|packer|fold) loads='50 75';;
esac
for C in TT SS FF;do
    for L in $loads;do
        CORNER=$C LOAD=$L "$OR_BIN" -threads 1 -no_init -exit loads.tcl > "$C.$L.report" 2>&1 || { tail -15 "$C.$L.report";exit 1; }
    done
done
