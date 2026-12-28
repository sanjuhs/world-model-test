#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir setup
cd setup
cp ../*.hex ../stream.sdc ../tb.sv ../reader.v "$src/setup.tcl" .
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit setup.tcl > setup.log 2>&1 || { tail -10 setup.log;exit 1; }
grep -E '^Design area|^worst slack' setup.log
