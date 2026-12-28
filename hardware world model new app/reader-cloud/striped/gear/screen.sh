#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/screen.tcl" .
for c in tt ss ff;do
    for f in 5 2 10;do
        out=$c.$f.rpt
        FF=$f LIB=$c.lib "$OR_BIN" -threads 1 -no_init -exit screen.tcl > "$out" 2>&1 || { tail -8 "$out";exit 1; }
        grep '^worst slack' "$out"|head -2
        grep '^Total' "$out" |head -2
    done
done
