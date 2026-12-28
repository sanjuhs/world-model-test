#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
: "${TOP:?set TOP to stream, fold, packer or bridge}"
: "${ASAP:?set ASAP to the absolute platform cache}"
: "${NETLIST:?set NETLIST to absolute mapped.v}"
export OR_BIN="${OR_BIN:-openroad}"
for f in block.sdc route.tcl repair.tcl screen.tcl;do cp "$src/$f" .;done
run() {
    name=$1
    file=$2
    n=$3
    "$OR_BIN" -threads "$n" -no_init -exit "$file" > "$name" 2>&1 || { tail -20 "$name";exit 1; }
}
run route.log route.tcl 2
for CORNER in SS FF;do
    export CORNER
    run "fix$CORNER.log" repair.tcl 2
done
for CORNER in TT SS FF;do
    export CORNER
    run "$CORNER.report" screen.tcl 1
done
sh "$src/loads.sh"
if [ "$TOP" != stream ];then sh "$src/local.sh";fi
python3 -B "$src/reduce.py" --one "$PWD"
