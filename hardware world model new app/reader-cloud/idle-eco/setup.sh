#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
d=$1
mkdir -p "$d"
for unit in tx rx checker; do
    from="$2/$unit"
    if [ "$unit" = checker ]; then from=$3; fi
    mkdir -p "$d/$unit"
    cp "$from/ss_opt.odb" "$from/ss_opt.v" "$from/reader.sdc" "$root/power.tcl" "$d/$unit"
    ln -sf "$READER_PDK"/liberty/*_tt_*lib "$d/$unit/tt.lib"
done
cd "$d"
cp "$root/idle.sv" .
iverilog -g2012 -Dfunctional -s tb -o idle idle.sv tx/ss_opt.v rx/ss_opt.v checker/ss_opt.v "$READER_PDK/ics55_LLSC_H7CR.v"
vvp ./idle > idle.log
