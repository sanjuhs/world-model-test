#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base="$src/../../stream/clocked"
mkdir final
cd final
cp "$src/repair25.tcl" ../*.hex ../tb.sv ../reader.v ../stream.sdc .
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit repair25.tcl > repair25.log 2>&1 || { tail -15 repair25.log; exit 1; }
grep -E '^worst slack|hold buffers|Design area' repair25.log
sh "$base/screen.sh"
sh "$base/check.sh"
