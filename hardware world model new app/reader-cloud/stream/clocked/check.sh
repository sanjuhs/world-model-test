#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
cp "$src/power.tcl" .
HALF=3000 sh "$src/gate.sh" > gate.log 2>&1 || { tail -25 gate.log; exit 1; }
mkdir edges
cd edges
for f in ../*.vcd ../*.vcdlog ../*.check ../opt.odb ../stream.sdc; do ln -s "$f" .; done
sed '/^foreach tag/i\
delete_clock [all_clocks]\
create_clock -name virtual -period 6.0\
set_input_delay -clock virtual 0 [get_ports clk]\
set_input_transition 0.050 [get_ports clk]
' "$src/power.tcl" > edges.tcl
for corner in tt ss ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit edges.tcl > "$corner.log" 2>&1 || { tail -15 "$corner.log"; exit 1; }
done
grep -E 'worst slack|^vcd|^Total' tt.log
