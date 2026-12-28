#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base="$src/../../stream/clocked"
mkdir wide
cd wide
cp "$src/wide.tcl" ../*.hex ../tb.sv ../reader.v ../stream.sdc .
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit wide.tcl > wide.log 2>&1 || { tail -15 wide.log; exit 1; }
grep -E '^worst slack|hold buffers|Design area' wide.log
sh "$src/chain.sh"
sh "$base/screen.sh"
ENGINE="$PWD" sh "$src/../../reduction/fold/arrival.sh"
ENGINE="$PWD" sh "$src/../../reduction/handoff/pins.sh"
sh "$base/check.sh"
