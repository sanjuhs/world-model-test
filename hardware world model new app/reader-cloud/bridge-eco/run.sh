#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
prev="$src/../stream"
work=$(mktemp -d /tmp/stripe-eco.XXXXXXXX)
echo "Bridge work $work"
PDK=${READER_PDK:-${TMPDIR:-/tmp}/reader-ics55-v1-cache}
PDK=$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$PDK")
OR_BIN=${OR_BIN:-openroad}
export PDK OR_BIN
python3 "$src/../../reader-prototype/digital/fetch_pdk.py" "$PDK"
for kind in early bridge; do
    mkdir "$work/$kind"
    sh "$src/physical.sh" "$work/$kind" "$kind"
done
cd "$work/bridge/ss_repair"
sh "$src/margin.sh"
python3 -B "$src/collect.py" "$work/early" "$work/bridge"
mkdir full
cp *.rom *.act *.expected full/
cd full
if [ -n "${STREAM_GATES:-}" ]; then
    iverilog -g2012 -Dfunctional -s three -o three ../three.sv ../reader.v "$STREAM_GATES" ../gates.v "$PDK/ics55_LLSC_H7CR.v"
else
    iverilog -g2012 -Dfunctional -DPIPELINE -s three -o three ../three.sv ../reader.v ../stream.v ../gates.v "$PDK/ics55_LLSC_H7CR.v"
fi
sh "$src/check.sh"
if [ -n "${STREAM_GATES:-}" ] && [ -n "${FRAME_BUILD:-}" ]; then
    iverilog -g2012 -Dfunctional -s three -o joined ../three.sv \
        "$FRAME_BUILD/tx/ss_opt.v" "$FRAME_BUILD/rx/ss_opt.v" \
        "$STREAM_GATES" ../gates.v "$PDK/ics55_LLSC_H7CR.v"
    vvp ./joined +mode=mixed +phase=0
    vvp ./joined +mode=mixed +abort
fi
