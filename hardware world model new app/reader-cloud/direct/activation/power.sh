#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/power.tcl" .
for c in tt ss ff;do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$c.power" 2>&1 || { tail -12 "$c.power";exit 1; }
    echo "$c"
    grep -E '^Total' "$c.power"
done
