#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
# This branch depends on the exact mapped names. Refuse to rewire a changed build.
python3 -B "$src/topology.py" gates.v before
mkdir output
cd output
cp "$src/tap.tcl" ../*.hex ../stream.sdc ../tb.sv ../reader.v .
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit tap.tcl > tap.log 2>&1 || { tail -20 tap.log; exit 1; }
if grep -E 'not found|disconnected' tap.log; then exit 1; fi
python3 -B "$src/topology.py" gates.v after
sh "$src/screen.sh"
sh "$src/check.sh"
# The missing RC drivers must all be dummy CTS balancing loads.
sed '/^report_parasitic_annotation/,$d' power.tcl > rc.tcl
printf 'report_parasitic_annotation -report_unannotated\nexit\n' >> rc.tcl
set -- "$PDK"/liberty/*_tt_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit rc.tcl > rc.log 2>&1
grep -q '^Found 52 unannotated drivers\.' rc.log
test "$(grep -Ec '^ clkload[0-9]+/Y$' rc.log)" = 52
