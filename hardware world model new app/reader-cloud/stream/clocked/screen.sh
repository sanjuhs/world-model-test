#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/screen.tcl" .
for c in tt ss ff; do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit screen.tcl > "$c.screen" 2>&1 || { tail -10 "$c.screen"; exit 1; }
done
