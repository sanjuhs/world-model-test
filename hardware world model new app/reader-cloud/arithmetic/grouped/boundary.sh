#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/boundary.tcl" .
pids=""
for c in tt ss ff;do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB=$1 "$OR_BIN" -threads 1 -no_init -exit boundary.tcl > "$c.bound" 2>&1 &
    pids="$pids $!"
done
for p in $pids;do wait "$p";done
