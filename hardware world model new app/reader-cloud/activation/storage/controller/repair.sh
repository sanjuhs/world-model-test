#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir -p repaired
cd repaired
cp "$here/feeder.sdc" .
echo 'set_max_transition 0.24 [current_design]' >> feeder.sdc
sed 's/stream.sdc/feeder.sdc/' "$here/../../../stream/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -16 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
