#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export ENDPOINT="$2" SIDE="$3"
mkdir -p "$1/$2"
cd "$1/$2"
cp "$root/reader.v" "$root/route.tcl" "$root/reader.sdc" "$root/ss_opt.tcl" .
sed "s/ENDPOINT/$2/" "$root/synth.ys" > build.ys
ln -sf "$READER_PDK"/liberty/*_tt_*lib tt.lib
ln -sf "$READER_PDK"/liberty/*_ss_*lib ss.lib
yosys -s build.ys > synth.log 2>&1
"$OR_BIN" -threads 1 -no_init -exit route.tcl > route.log 2>&1
LIB=ss.lib "$OR_BIN" -threads 1 -no_init -exit ss_opt.tcl > eco.log 2>&1
