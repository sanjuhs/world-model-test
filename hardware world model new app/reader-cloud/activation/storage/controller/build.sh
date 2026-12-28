#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$here/../../../stream"
cp "$here/feeder.sdc" .
cat "$here/feeder.v" "$1" > feeder.v
ln -sf "$PDK"/liberty/*_tt_*lib tt.lib
sed 's/stream/feeder/g' "$prev/synth.ys" > synth.ys
sed -e 's/stream/feeder/g' -e 's/repair_design$/repair_design -slew_margin 45 -cap_margin 25/' "$prev/route.tcl" > route.tcl
yosys -s synth.ys > synth.log 2>&1
sed 's/ signed \[/ [/g' mapped.v > synth.v
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1 || { tail -12 route.log; exit 1; }
tail -6 route.log
