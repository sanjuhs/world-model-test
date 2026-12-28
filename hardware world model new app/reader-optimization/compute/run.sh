#!/bin/sh
# External work directory keeps technology views and gate traces out of the tree.
set -eu
SRC=$(CDPATH='' cd "$(dirname "$0")" && pwd)
PDK=${READER_PDK:-${TMPDIR:-/tmp}/reader-ics55-v1-cache}
PDK=$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$PDK")
export PDK
OR_BIN=${OR_BIN:-openroad}
for tool in python3 yosys iverilog vvp "$OR_BIN"; do command -v "$tool" >/dev/null; done
WORK=$(mktemp -d /tmp/dot55.XXXXXXXX)
echo "External build directory $WORK"
python3 "$SRC/../../reader-prototype/digital/fetch_pdk.py" "$PDK"
cp "$SRC"/dot.v "$SRC"/tb.sv "$SRC"/dot.sdc "$SRC"/synth.ys "$SRC"/*.tcl "$WORK/"
cd "$WORK"
python3 "$SRC/vectors.py"
iverilog -g2012 -s tb -o rtl tb.sv dot.v
for mode in random correlated idle; do vvp ./rtl "+mode=$mode" > "rtl_$mode.log"; done
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
yosys -s synth.ys > synth.log 2>&1
# OpenSTA expects structural wires without signed qualifiers. Arithmetic
# has already been lowered to gates. Check this netlist against the RTL below.
sed 's/ signed \[/ [/g' synth.v > structural.v
mv structural.v synth.v
for stage in route repair; do
    "$OR_BIN" -threads 2 -no_init -exit "$stage.tcl" > "$stage.log" 2>&1
done
iverilog -g2012 -Dfunctional -s tb -o gate tb.sv gates.v "$PDK/ics55_LLSC_H7CR.v"
for mode in random correlated idle; do
    vvp ./gate "+mode=$mode" +dump > "gate_$mode.log"
done
for corner in tt ss ff; do
    set -- "$PDK"/liberty/*_${corner}_*lib
    [ "$#" = 1 ]
    LIB="$1" "$OR_BIN" -threads 2 -no_init -exit power.tcl > "$corner.log" 2>&1
done
python3 "$SRC/collect.py" "${DOT_RESULTS:-$SRC/results}"
