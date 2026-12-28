#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir take
cd take
cp "$src/take.tcl" ../*.hex ../stream.sdc ../tb.sv ../reader.v .
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit take.tcl > take.log 2>&1 || { tail -20 take.log; exit 1; }
grep -E '^Design area|^worst slack|x_take \(out\)' take.log
