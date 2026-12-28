#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export TOP=compact SHORT=1 DESIGN="$PWD" REPLAY="$PWD" LOAD=8 CORNER=TT
cp "$src/profile.tcl" .
# Keep both clock treatments. Select the actual VCD clocks for power.
sed -e 's|set scope tb/dut|set scope run/reader|' \
    -e 's|set modes {quiet random quantized}|set modes {quiet repeat8 rotate8 repeat14 rotate14 zeros}|' \
    -e '/^estimate_parasitics/i\
source profile.tcl
' "$src/../meter.tcl" > power.tcl
for PROFILE in base local short medium long;do
    export PROFILE
    "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$PROFILE.power" 2>&1 || { tail -14 "$PROFILE.power";exit 1; }
    grep '^Total' "$PROFILE.power" | tail -6
done
