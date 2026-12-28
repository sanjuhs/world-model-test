#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/measure.tcl" .
for c in tt ss ff; do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit measure.tcl > "$c.log" 2>&1 || { tail -20 "$c.log"; exit 1; }
    grep -E '^worst slack|^Total' "$c.log"
done
