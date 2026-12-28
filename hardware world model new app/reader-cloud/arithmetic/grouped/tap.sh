#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
ref=$src/../../stream/clocked
mkdir output
cd output
cp ../*.hex ../stream.sdc ../tb.sv ../reader.v .
python3 -B "$src/tap.py" > topology.txt
sed '/^make_net take_internal/,/^connect_pin x_take take_driver\/Y/c\
source fork.tcl
' "$ref/tap.tcl" > tap.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit tap.tcl > tap.log 2>&1 || { tail -12 tap.log;exit 1; }
if grep -E 'not found|disconnected' tap.log;then exit 1;fi
grep -E '^Design area|^worst slack|x_take \(out\)' tap.log
