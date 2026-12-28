#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$src/../../digital"
export READER_PDK="$PDK" ENDPOINT=gear SIDE=$1
cp "$src/gear.v" reader.v
cp "$src/gear.sdc" reader.sdc
cp "$prev/route.tcl" "$prev/ss_opt.tcl" .
for c in tt ss ff;do ln -s "$PDK"/liberty/*_${c}_*lib "$c.lib";done
sed -e 's/ENDPOINT/gear/g' -e '/^synth -top/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32
' "$prev/synth.ys" > synth.ys
yosys -s synth.ys > synth.log 2>&1 || { tail -10 synth.log;exit 1; }
python3 -B "$src/leaf.py" "$2"
"$OR_BIN" -threads 1 -no_init -exit route.tcl > route.log 2>&1 || { tail -10 route.log; exit 1; }
LIB=ss.lib "$OR_BIN" -threads 1 -no_init -exit ss_opt.tcl > repair.log 2>&1 || { tail -10 repair.log;exit 1; }
grep -E '^Design area|^worst slack' repair.log
