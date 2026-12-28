#!/bin/sh
# Slow-corner repair, preserving the original paired TT netlist.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1/eco"
cd "$1/eco"
cp ../32_1/opt.odb ../32_1/reader.sdc ../32_1/reader.v "$root/ss_opt.tcl" .
set -- "$READER_PDK"/liberty/*_ss_*lib
LIB="$1" RATE=1 "$OR_BIN" -threads 1 -no_init -exit ss_opt.tcl > eco.log 2>&1
cp ss_opt.odb opt.odb
cp ss_opt.v gates.v
sh "$root/test.sh" "$PWD" 32 > check.log
python3 "$root/audit.py" 1 > audit.log
sh "$root/io.sh" "$PWD"
sh "$root/evaluate.sh" "$PWD" > eval.log
