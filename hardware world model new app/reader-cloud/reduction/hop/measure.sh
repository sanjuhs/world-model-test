#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/measure.tcl" .
for c in tt ss ff;do
  set -- "$PDK"/liberty/*_${c}_*lib
  for load in 100 200 400;do
    FF=$load LIB="$1" "$OR_BIN" -threads 1 -no_init -exit measure.tcl > "$c.$load.log" 2>&1 || { tail -15 "$c.$load.log"; exit 1; }
    echo "$c $load";grep -E '^worst slack|^Total' "$c.$load.log"|head -4
  done
done
