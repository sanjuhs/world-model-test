#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/$1.tcl" .
for c in tt ss ff; do
    set -- "$1" "$PDK"/liberty/*_${c}_*lib
    LIB="$2" "$OR_BIN" -threads 1 -no_init -exit "$1.tcl" > "$c.$1" 2>&1 || { tail "$c.$1"; exit 1; }
done
