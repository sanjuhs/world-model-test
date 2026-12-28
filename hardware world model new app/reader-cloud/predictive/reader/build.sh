#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export TOP=rx
case "$1" in tx|txbuf) export TOP=tx ;; esac
export NETLIST="$PWD/mapped.v"
python3 -B "$src/map_reader.py" "${1%buf}" || { tail -10 synth.log; exit 1; }
cp "$src/block.sdc" "$src/../physical/repair.tcl" .
sed -e 's/{stream 63 fold 43 packer 77 bridge 46}/{tx 25 rx 35}/' \
    -e 's/if {\$top eq "bridge" || \$top eq "fold"}/if {$top eq "rx"}/' \
    "$src/../physical/route.tcl" > route.tcl
if [ "$1" = txbuf ];then
    sed 's/if {\$top eq "rx"}/if {$top eq "tx"}/' route.tcl > buffered.tcl
    cp buffered.tcl route.tcl
fi
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1 || { tail -14 route.log; exit 1; }
for c in SS FF; do
    CORNER="$c" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > "$c.fix" 2>&1 || { tail -12 "$c.fix";exit 1; }
    grep '^worst slack\|^Design area' "$c.fix" |tail -3
done
