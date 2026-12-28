#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$src/../../stream"
if [ "$1" != plain ]; then python3 -B "$src/split.py" "$1" > split.log; fi
sed 's/ signed \[/ [/g' mapped.v > synth.v
sed -e 's/stream/fold/g' -e 's/300 300/180 180/' -e 's/296 296.8/176 176.4/' \
    -e 's/repair_design$/repair_design -slew_margin 30 -cap_margin 20/' "$prev/route.tcl" > route.tcl
"$OR_BIN" -threads 1 -no_init -exit route.tcl > route.log 2>&1 || { tail -20 route.log; exit 1; }
mkdir repaired
cd repaired
cp ../fold.sdc .
sed -e 's/stream.sdc/fold.sdc/' -e 's/-hold_margin 0.025/-hold_margin 0.065/' "$prev/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -20 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
mkdir fix
cd fix
cp ../fold.sdc .
sed 's/stream.sdc/fold.sdc/' "$prev/clocked/hold.tcl" > hold.tcl
set -- "$PDK"/liberty/*_ff_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit hold.tcl > hold.log 2>&1 || { tail -20 hold.log; exit 1; }
grep -E '^Design area|^worst slack' hold.log
