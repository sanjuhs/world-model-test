#!/bin/sh
# Full flow uses a temporary build tree with sibling experiment directories.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
PDK=${READER_PDK:-${TMPDIR:-/tmp}/reader-ics55-v1-cache}
PDK=$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$PDK")
OR_BIN=${OR_BIN:-openroad}
export PDK OR_BIN
root=$(mktemp -d /tmp/stream55.XXXXXXXX)
echo "Build tree $root"
python3 "$src/../../reader-prototype/digital/fetch_pdk.py" "$PDK"
for kind in base pipeline gated; do
    mkdir "$root/$kind"
    cd "$root/$kind"
    cp "$src"/tb.sv "$src"/stream.v "$src"/stream.sdc "$src"/../digital/reader.v "$src"/*.tcl "$src"/gate.sh "$src"/slower.sh "$src"/repair.sh .
    if [ "$kind" = base ]; then
        cp "$src/synth.ys" .
        script=synth.ys
        python3 -B "$src/vectors.py"
    else
        script=pipeline.ys
        cp "$src/pipeline.ys" .
        python3 -B "$src/vectors.py" --pipelined
    fi
    if [ "$kind" = gated ]; then
        # Decouple drain cancellation from same-edge fault checks. Outputs
        # remain suppressed immediately. Gate the six wide enable banks.
        sed 's/if (stop) begin/if (!rst_n || fault) begin/g' "$src/stream.v" > stream.v
        sed '/^synth -top/a\
clockgate -pos ICGX4H7R E:CK:ECK -min_net_size 32
' "$src/pipeline.ys" > pipeline.ys
    fi
    ln -s "$PDK"/liberty/*_tt_*lib tt.lib
    yosys -s "$script" > synth.log 2>&1
    sed 's/ signed \[/ [/g' mapped.v > synth.v
    "$OR_BIN" -threads 2 -no_init -exit route.tcl > route.log 2>&1
    sh gate.sh
    if [ "$kind" = pipeline ]; then
        sh slower.sh
        sh repair.sh
    fi
done
python3 -B "$src/collect.py" "$root/base" "$root/pipeline" "$root/gated"
