#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base=$(CDPATH='' cd "$src/../.." && pwd)
stream="$base/stream"
mode=$1
size=$2
case "$mode" in
   both|loaded) gates=7; enable=1 ;;
   fast) gates=4; enable=0 ;;
   ref) gates=0; enable=-1 ;;
   *) exit 2 ;;
esac
python3 -B "$src/map.py" rtl "$enable"
python3 -B "$stream/stripe.py"
cp "$base/digital/reader.v" "$stream/three.sv" "$stream/stream.v" "$stream/bridge.sdc" .
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
sed 's/stream/bridge/g' "$stream/synth.ys" > map.ys
if [ "$mode" = ref ]; then cp map.ys synth.ys
else sed '/^synth/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 64
' map.ys > synth.ys; fi
sed -e 's/stream/bridge/g' -e 's/300 300/185 185/' -e 's/296 296.8/181 180.6/' -e 's/repair_design$/repair_design -slew_margin 50 -cap_margin 28/' "$stream/route.tcl" > route.tcl
yosys -s synth.ys > synth.log 2>&1
python3 -B "$src/map.py" "$gates" "$size"
if [ "$mode" = loaded ]; then python3 -B "$src/loads.py"; fi
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1
mkdir repaired
cp *.v *.sv *.act *.expected *.rom bridge.sdc repaired/
cd repaired
sed 's/stream.sdc/bridge.sdc/' "$stream/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit repair.tcl > repair.log 2>&1
grep -E '^worst slack|^Design area' repair.log
