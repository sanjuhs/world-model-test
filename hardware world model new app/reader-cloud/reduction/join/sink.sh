#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/sink.tcl" "$PACKER/packer.sdc" .
pids=""
for c in tt ss ff;do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB=$1 "$OR_BIN" -threads 1 -no_init -exit sink.tcl > "$c.sink" 2>&1 &
    pids="$pids $!"
done
for pid in $pids;do wait "$pid";done
