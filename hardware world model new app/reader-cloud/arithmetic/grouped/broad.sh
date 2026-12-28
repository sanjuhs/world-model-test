#!/bin/sh
# Incremental setup repair with a slowly slewing bridge and late activations.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir broad
cd broad
cp ../*.hex ../stream.sdc ../tb.sv ../reader.v .
cp stream.sdc both.sdc
sed -n '/^set_input_transition -min .025/,/^set_output_delay -clock word/p' "$src/boundary.tcl" >> both.sdc
sed -e 's/read_sdc stream.sdc/read_sdc both.sdc/' -e '/^set_output_delay -clock word -max 2.80/d' "$src/setup.tcl" > broad.tcl
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 1 -no_init -exit broad.tcl > repair.log 2>&1 || { tail -10 repair.log;exit 1; }
grep -E '^Design area|^worst slack' repair.log
sh "$src/boundary.sh"
sh "$src/meter.sh" > meter.log
