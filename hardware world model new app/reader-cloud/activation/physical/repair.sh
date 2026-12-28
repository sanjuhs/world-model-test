#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir -p repaired
cd repaired
cp "$here/share.sdc" .
cat >> share.sdc <<'SDC'
set_input_transition 0.15 [get_ports take*]
set_load 0.008 [get_ports x*]
set_max_transition 0.18 [current_design]
SDC
sed 's/stream.sdc/share.sdc/' "$here/../../stream/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -16 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
