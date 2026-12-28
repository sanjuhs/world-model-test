#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
export SIDE="$3" ICG="$4" RATE=2
cp "$root/reader.v" "$root/route.tcl" "$root/reader.sdc" .
sed "s/WIDTH_TOKEN/$2/" "$root/synth.ys" > build.ys
if [ "$ICG" = 0 ]; then sed '/^clockgate/d' build.ys > temp.ys; mv temp.ys build.ys; fi
sed '/^  PIN ECK$/,/^  END ECK$/s/USE CLOCK/USE SIGNAL/' "$READER_PDK/ics55_LLSC_H7CR_ecos.lef" > cells.lef
ln -sf "$READER_PDK"/liberty/*_tt_*lib tt.lib
yosys -s build.ys > synth.log 2>&1
"$OR_BIN" -threads 1 -no_init -exit route.tcl > route.log 2>&1
