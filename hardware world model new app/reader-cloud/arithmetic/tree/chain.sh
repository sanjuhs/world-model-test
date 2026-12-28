#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export ENGINE=$PWD
# Combine bridge and activation controller envelopes at each corner.
sed -e '/^set_input_transition -min/i\
report_parasitic_annotation -report_unannotated\
set_input_delay -clock word -max 3.900 [get_ports x]\
set_input_transition -min 0.025 [get_ports x]\
set_input_transition -max 0.300 [get_ports x]
' -e '/^    report_checks -from/a\
    puts TAKE\
    report_checks -to [get_ports x_take] -path_delay min_max -fields {slew capacitance} -digits 6
' -e 's/1.500 1.750 2.000/1.350 1.500 1.750 2.000/' "$src/../../reduction/handoff/engine.tcl" > chain.tcl
for c in tt ss ff; do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit chain.tcl > "$c.chain" 2>&1 || { tail -10 "$c.chain";exit 1; }
    grep '^worst slack' "$c.chain"
done
