#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir -p fix
cd fix
cp "$src/hold.tcl" ../*.hex ../stream.sdc ../tb.sv ../reader.v .
set -- "$PDK"/liberty/*_ff_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit hold.tcl > hold.log 2>&1 || { tail -20 hold.log; exit 1; }
grep -E '^Design area|^worst slack|hold buffers' hold.log
sh "$src/check.sh"
