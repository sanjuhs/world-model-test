#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
ctl="$src/../controller"
prev="$src/../../../stream"
cat "$src/readpath.v" "$src/../address/address_seq.v" "$ctl/feeder.v" "$ctl/group.v" "$ctl/ring.v" "$src/../../share.v" > readpath.v
cp "$src/readpath.sdc" stream.sdc
ln -sf "$PDK"/liberty/*_tt_*lib tt.lib
sed -e 's/stream/readpath/g;s/-top readpath/-top readpath -flatten/' -e '/^synth -top/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32
' "$prev/synth.ys" > synth.ys
yosys -s synth.ys > synth.log 2>&1
python3 -B "$ctl/split.py" "$1"
sed 's/ signed \[/ [/g' mapped.v > synth.v
sed 's/link_design stream/link_design readpath/;s/repair_design$/repair_design -slew_margin 45 -cap_margin 25/' "$prev/route.tcl" > route.tcl
"$OR_BIN" -threads 2 -no_init -exit route.tcl >route.log 2>&1 || { tail -15 route.log; exit 1; }
mkdir -p repaired
cd repaired
cp ../stream.sdc .
echo 'set_max_transition 0.18 [current_design]' >> stream.sdc
set -- "$PDK"/liberty/*_ss_*lib
cp "$prev/repair.tcl" .
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -12 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
