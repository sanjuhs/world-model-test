#!/bin/sh
# Run inside the first repaired layout. Make an independent derivative.
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir early
cd early
cp "$here/compact.sdc" screen.sdc
cp screen.sdc compact.sdc
cat >> compact.sdc <<'SDC'
set_input_transition -min 0.014 [get_ports q*]
set_input_transition -max 0.500 [get_ports q*]
set_input_delay -clock slow -max 3.60 [get_ports q*]
set_max_transition 0.18 [current_design]
SDC
sed 's/stream.sdc/compact.sdc/;s/-hold_margin 0.025/-hold_margin 0.065/' "$here/../../../stream/repair.tcl" > repair.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -15 repair.log; exit 1; }
grep -E '^Design area|^worst slack' repair.log
