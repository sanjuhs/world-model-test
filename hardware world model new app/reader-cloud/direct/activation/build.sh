#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$src/../../stream"
ctl="$src/../../activation/storage/controller"
n=$1
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
cp "$src/reader.v" .
sed "s/stream/reader/g;s/-top reader/-top reader -flatten/; /^read_verilog/a\\
chparam -set NB $n reader
/^synth -top/a\\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32
" "$prev/synth.ys" > synth.ys
sed 's/assert len(original)==4/assert len(original)==3/;s/in (96,128)/in (32,128)/' "$ctl/split.py" > split.py
if [ "${2:-}" = driven ]; then
    echo 'read_liberty -lib tt.lib' > driven.ys
    sed 's/read_verilog reader.v/read_verilog -DDRIVEN reader.v/' synth.ys >> driven.ys
    mv driven.ys synth.ys
fi
yosys -s synth.ys > synth.log 2>&1 || { tail -15 synth.log;exit 1; }
python3 -B split.py 16
sed 's/ signed \[/ [/g' mapped.v > synth.v
sed 's/link_design stream/link_design reader/;s/300 300/152 152/;s/296 296.8/148 148.4/;s/repair_design$/repair_design -slew_margin 45 -cap_margin 25/' "$prev/route.tcl" > route.tcl
cp "$src/reader.sdc" stream.sdc
if [ "$n" != 1 ]; then
    echo 'set_load 0.080 [get_ports {addr* gweb}]' >> stream.sdc
fi
"$OR_BIN" -threads 1 -no_init -exit route.tcl >route.log 2>&1 || { tail -15 route.log; exit 1; }
mkdir repaired
cd repaired
cp ../stream.sdc .
echo 'set_max_transition 0.18 [current_design]' >> stream.sdc
set -- "$PDK"/liberty/*_ss_*lib
sed 's/-hold_margin 0.025/-hold_margin 0.075/' "$prev/repair.tcl" > repair.tcl
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -12 repair.log;exit 1; }
grep -E '^Design area|^worst slack' repair.log
