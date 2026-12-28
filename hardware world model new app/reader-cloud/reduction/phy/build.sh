#!/bin/sh
# Same four-phase constraints as reader-cloud/digital, add file mask.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev=$src/../../digital
export READER_PDK=$PDK ENDPOINT=$1 SIDE=$2
cp "$src/../fixed/reader.v" "$prev/route.tcl" "$prev/ss_opt.tcl" .
sed 's/in_valid in_data\*/in_valid in_data* in_mask*/g' "$prev/reader.sdc" > reader.sdc
sed "s/ENDPOINT/$ENDPOINT/" "$prev/synth.ys" > synth.ys
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
ln -s "$PDK"/liberty/*_ss_*lib ss.lib
ln -s "$PDK"/liberty/*_ff_*lib ff.lib
yosys -s synth.ys > synth.log 2>&1 || { tail -10 synth.log;exit 1; }
"$OR_BIN" -threads 1 -no_init -exit route.tcl > route.log 2>&1 || { tail -8 route.log;exit 1; }
LIB=ss.lib "$OR_BIN" -threads 1 -no_init -exit ss_opt.tcl > repair.log 2>&1 || { tail -10 repair.log;exit 1; }
echo "$ENDPOINT $SIDE"
grep -E '^Design area|^worst slack' repair.log
