#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/arrival.tcl" .
for c in tt ss ff; do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit arrival.tcl > "$c.arrival" 2>&1 || { tail -20 "$c.arrival"; exit 1; }
    grep '(out)' "$c.arrival" | awk '{print $3,$5}' |sort -n |tail -3
done
