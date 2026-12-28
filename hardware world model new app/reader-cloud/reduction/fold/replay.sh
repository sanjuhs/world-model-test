#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
python3 -B "$src/cases.py"
engine="$src/../../stream/stream.v"
if [ "${1:-}" = paired ]; then
    engine="$ENGINE/gates.v"
    set -- gates.v "$PDK/ics55_LLSC_H7CR.v"
elif [ "${1:-}" = gates ]; then
    set -- gates.v "$PDK/ics55_LLSC_H7CR.v"
else
    set -- "$src/fold.v"
fi
iverilog -g2012 -DPIPELINE -Dfunctional -s tb -o sim "$src/tb.sv" "$src/../../digital/reader.v" "$engine" "$@"
for name in $(tail -n +2 cases.csv | cut -d, -f1); do
    case "$engine" in
        */gates.v) case "$name" in random|quantized|quiet|edge|stall2|stall3|abort|bad_scale) ;; *) continue ;; esac ;;
    esac
    vvp ./sim "+mode=$name" > "$name.check" || { tail -5 "$name.check"; exit 1; }
    grep '^PASS ' "$name.check"
done
for name in random quantized quiet; do
    vvp ./sim "+mode=$name" +dump > "$name.activity" || { tail -5 "$name.activity"; exit 1; }
    grep '^ACTIVITY ' "$name.activity"
done
