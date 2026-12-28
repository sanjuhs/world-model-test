#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/envelope.tcl" .
for c in tt ss ff; do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit envelope.tcl > "$c.env" 2>&1 || { tail "$c.env"; exit 1; }
done
