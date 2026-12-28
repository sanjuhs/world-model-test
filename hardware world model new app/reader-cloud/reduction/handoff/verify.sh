#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d /tmp/handoff-test.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
cd "$work"
fixed="$src/../fixed"
python3 -B "$fixed/prepare.py" > prepare.log
for i in 0 1;do
    python3 -B "$src/map.py" rtl "$i"
    iverilog -g2012 -s pace -o sim "$src/bench.sv" "$fixed/reader.v" bridge.v
    for p in 0 1 2;do
        for mode in random quantized maskwalk escapes;do
            vvp sim +mode=$mode +period=196 +phase=$p | grep '^PASS,'
        done
    done
done
cd "$src"
python3 -B -m unittest -v test_handoff
