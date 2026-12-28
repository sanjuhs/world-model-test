#!/bin/sh
# All EDA intermediates and upstream views live outside the checkout.
set -eu
SRC=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export SRC
PDK=${READER_PDK:-${TMPDIR:-/tmp}/reader-ics55-v1-cache}
PDK=$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$PDK")
export PDK
OR_BIN=${OR_BIN:-openroad}
export OR_BIN
WORK=$(mktemp -d /tmp/reader55.XXXXXXXX)
printf 'Work directory: %s\n' "$WORK"
export MPLBACKEND=Agg
for tool in yosys iverilog vvp python3 "$OR_BIN"; do command -v "$tool" >/dev/null; done
python3 "$SRC/fetch_pdk.py" "$PDK"
python3 "$SRC/stimulus.py" "$WORK"
cp "$SRC"/reader.v "$SRC"/tb.sv "$SRC"/synth.ys "$SRC"/reader.sdc "$SRC"/*.tcl "$WORK/"
cd "$WORK"
ln -s "$PDK"/liberty/*_tt_*lib tt.lib
"$SRC/test.sh" > rtl.log 2>&1
yosys -s synth.ys > synth.log 2>&1
"$OR_BIN" -threads 4 -no_init -exit route.tcl > route.log 2>&1
"$OR_BIN" -threads 4 -no_init -exit optimize.tcl > optimize.log 2>&1
cmp gates.v routed.v
grep '^ROUTED 1' optimize.log
test ! -s drc.rpt
"$SRC/gates.sh" > gate.log 2>&1
python3 "$SRC/route_summary.py" routed.def .
python3 "$SRC/length_rc.py" > length.log
"$SRC/corners.sh" global
"$SRC/corners.sh" length
"$SRC/derate.sh"
"$OR_BIN" -threads 2 -no_init -exit rxcheck.tcl > rxcheck.log 2>&1
python3 "$SRC/crosscheck.py" "$WORK" > crosscheck.log
out=${READER_RESULTS:-$SRC/results}
python3 "$SRC/collect.py" "$out"
cp crosscheck.log "$out/logs/"
echo "Reports exported to $out"
