#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/stream.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
for kind in base pipeline gated; do
    echo "RTL $kind"
    cp "$src/stream.v" .
    case "$kind" in
        base) flags=""; py="" ;;
        pipeline) flags="-DPIPELINE"; py="--pipelined" ;;
        gated)
            flags="-DPIPELINE"; py="--pipelined"
            sed 's/if (stop) begin/if (!rst_n || fault) begin/g' "$src/stream.v" > stream.v ;;
    esac
    python3 -B "$src/vectors.py" $py
    cmp verification.csv "$src/verification.csv"
    iverilog -g2012 $flags -s tb -o rtl "$src/tb.sv" "$src/../digital/reader.v" stream.v
    for mode in random quantized quiet edge stall1 stall2 stall3 abort bad_scale silent_flip; do
        vvp ./rtl "+mode=$mode" > "$mode.log" || { cat "$mode.log"; exit 1; }
        grep "^PASS $mode " "$mode.log"
    done
done
python3 -B "$src/stress.py"
cmp stress.csv "$src/stress.csv"
echo "PASS stress"
sh "$src/replay.sh"
