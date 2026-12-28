#!/bin/sh
# Standalone, temporary Icarus regression. No generated files in the checkout.
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d "${TMPDIR:-/tmp}/reader-rtl.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
python3 stimulus.py "$work"
iverilog -g2005 -tnull -s reader reader.v
iverilog -g2012 -s tb -o "$work/sim" tb.sv reader.v
cd "$work"
for mode in random correlated; do
    for activity in full target idle; do
        vvp ./sim "+mode=$mode" "+activity=$activity" +slots=1024
    done
    for activity in full target; do
        vvp ./sim "+mode=$mode" "+activity=$activity" +slots=1024 +faults=1
    done
done
