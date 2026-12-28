#!/bin/sh
set -eu
: "${READER_PDK:?}" "${OR_BIN:?}"
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
cp "$root/reader.v" "$root/route.tcl" "$root/../../reader-prototype/digital/reader.sdc" .
sed "s/WIDTH_TOKEN/$2/" "$root/synth.ys" > build.ys
# This router's dbNet::getFirstOutput ignores LEF USE CLOCK outputs.
# Change only the ECK usage on a temporary copy. CTS explicitly targets these pins.
sed '/^  PIN ECK$/,/^  END ECK$/s/USE CLOCK/USE SIGNAL/' "$READER_PDK/ics55_LLSC_H7CR_ecos.lef" > cells.lef
ln -sf "$READER_PDK"/liberty/*_tt_*lib tt.lib
yosys -s build.ys > synth.log 2>&1
"$OR_BIN" -threads 1 -no_init -exit route.tcl > route.log 2>&1
