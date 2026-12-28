#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
if [ "$1" != plain ]; then
    python3 -B "$src/clocked/split.py" "$1" > split.log
fi
sed 's/ signed \[/ [/g' mapped.v > synth.v
cp "$src"/stream.sdc "$src"/route.tcl .
"$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1 || { tail -20 route.log; exit 1; }
mkdir repaired
cd repaired
cp "$src"/repair.tcl "$src"/tb.sv "$src"/../digital/reader.v .
sed 's/period 2.0/period 5.0/' "$src/stream.sdc" > stream.sdc
set -- "$PDK"/liberty/*_ss_*lib
LIB="$1" "$OR_BIN" -threads 2 -no_init -exit repair.tcl > repair.log 2>&1 || { tail -20 repair.log; exit 1; }
sed 's/period 2.0/period 6.0/' "$src/stream.sdc" > stream.sdc
sed -n '/^set_clock_uncertainty/,/^set_input_delay .*min/p' "$src/guard.tcl" >> stream.sdc
python3 -B "$src/vectors.py" --pipelined > vectors.log
grep -E 'worst slack|Design area' repair.log
