#!/bin/sh
# Run in an empty, external directory with absolute PDK and OR_BIN.
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$here/../../../stream"
cat "$here/compact.v" "$here/../controller/ring.v" "$here/../../share.v" > compact.v
cp "$here/compact.sdc" compact.sdc
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
sed 's/stream/compact/g;s/-top compact/-top compact -flatten/' "$prev/synth.ys" > flat.ys
sed '/^synth -top/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32
' flat.ys > synth.ys
yosys -s synth.ys > synth.log 2>&1 || { tail -25 synth.log; exit 1; }
python3 -B "$here/../controller/split.py" 16
sed 's/ signed \[/ [/g' mapped.v > synth.v
sed -e 's/stream/compact/g' -e 's/300 300/196 196/' -e 's/296 296.8/192 191.8/' \
    -e 's/repair_design$/repair_design -slew_margin 45 -cap_margin 25/' "$prev/route.tcl" > route.tcl
echo 'set_output_delay -clock slow -min -0.62 [get_ports {addr* ceb}]' >> compact.sdc
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1 || { tail -15 route.log; exit 1; }
grep -E '^Design area|^worst slack' route.log
mkdir repaired
cd repaired
cp "$here/compact.sdc" screen.sdc
cp screen.sdc compact.sdc
echo 'set_max_transition 0.18 [current_design]' >> compact.sdc
sed 's/stream.sdc/compact.sdc/' "$prev/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -15 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
