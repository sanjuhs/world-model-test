#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
ref="$src/../../reduction/packer"
prev="$src/../../stream"
cp "$src/packer.v" "$ref/packer.sdc" .
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
cat > synth.ys <<'EOT'
read_liberty -lib tt.lib
read_verilog -DPHYSICAL packer.v
synth -top packer -noabc
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 16
dfflibmap -liberty tt.lib
abc -liberty tt.lib
clean
stat -liberty tt.lib
write_verilog -noattr -noexpr -nodec -nohex -simple-lhs mapped.v
EOT
sed 's/-DPHYSICAL/-DPHYSICAL -DTREE/' synth.ys > tree.ys
mv tree.ys synth.ys
sed -e 's/-max 4.50/-max 3.50/' -e 's/set_load .030/set_load .100/' packer.sdc > tree.sdc
mv tree.sdc packer.sdc
yosys -s synth.ys > synth.log 2>&1 || { tail -25 synth.log; exit 1; }
sed "s/>=72/>=24/" "$ref/split.py" > split.py
python3 -B split.py "${1:-16}"
sed 's/ signed \[/ [/g' mapped.v > synth.v
grep -E 'ICGX4H7R|Chip area' synth.log |tail -5
sed -e 's/stream/packer/g' -e 's/300 300/225 225/' -e 's/296 296.8/221 220.2/' \
    -e 's/repair_design$/repair_design -slew_margin 25 -cap_margin 10/' "$prev/route.tcl" > route.tcl
"$OR_BIN" -threads 3 -no_init -exit route.tcl > route.log 2>&1 || { tail -15 route.log; exit 1; }
grep -E '^Design area|^worst slack' route.log
mkdir repaired
cd repaired
cp ../packer.sdc .
sed -e 's/stream.sdc/packer.sdc/' -e 's/-hold_margin 0.025/-hold_margin 0.085/' "$prev/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -20 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
