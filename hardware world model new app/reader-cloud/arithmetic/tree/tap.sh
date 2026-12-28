#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base="$src/../../stream/clocked"
mode=$1
mkdir -p "$mode"
cd "$mode"
cp "$src/tap.tcl" ../*.hex ../tb.sv ../reader.v ../stream.sdc .
if [ "$mode" = close ]; then export MOVE=1; fi
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit tap.tcl > tap.log 2>&1 || { tail -10 tap.log; exit 1; }
grep -E '^worst slack|x_take \(out\)|Design area' tap.log
sh "$base/screen.sh"
