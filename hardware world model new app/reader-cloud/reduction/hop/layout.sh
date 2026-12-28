#!/bin/sh
# Run from a unique build directory.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$src/../../stream"
width=$1
flags=
if [ "${2:-}" != base ]; then flags=-DPREFIX; fi
cp "$src/hop.v" "$src/hop.sdc" .
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
cat > synth.ys <<EOT
read_liberty -lib tt.lib
read_verilog -DPHYSICAL $flags hop.v
chparam -set W $width hop
synth -top hop -noabc
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 16
dfflibmap -liberty tt.lib
abc -liberty tt.lib
clean
stat -liberty tt.lib
write_verilog -noattr -noexpr -nodec -nohex -simple-lhs mapped.v
EOT
if [ "${2:-}" = split ]; then
    sed '/^clean$/i\
setattr -unset keep
' synth.ys > trim.ys
    mv trim.ys synth.ys
fi
yosys -s synth.ys > synth.log 2>&1 || { tail -25 synth.log; exit 1; }
if [ "${2:-}" = split ]; then python3 -B "$src/split.py"; fi
sed 's/ signed \[/ [/g' mapped.v > synth.v
grep -E 'ICGX4H7R|BUFX16H7R|Chip area' synth.log |tail -5
sed -e 's/stream/hop/g' -e 's/300 300/130 130/' -e 's/296 296.8/126 126/' \
    -e 's/repair_design$/repair_design -slew_margin 25 -cap_margin 10/' "$prev/route.tcl" > route.tcl
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1 || { tail -15 route.log; exit 1; }
grep -E '^Design area|^worst slack' route.log
mkdir repaired
cd repaired
cp ../hop.sdc .
sed 's/stream.sdc/hop.sdc/' "$prev/repair.tcl" > repair.tcl
if [ "${2:-}" = split ]; then
    sed 's/-hold_margin 0.025/-hold_margin 0.090/' repair.tcl > adjust.tcl
    mv adjust.tcl repair.tcl
fi
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -20 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
