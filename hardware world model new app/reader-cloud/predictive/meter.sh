#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export TOP="$1" DESIGN="$2" REPLAY="$3"
cp "$src/meter.tcl" "$TOP.meter.tcl"
case "$TOP" in
    stream) points="5 10 20";;
    fold|packer|bridge) points="50 75 100";;
    *) exit 2;;
esac
if [ "${SHORT:-0}" = 1 ]; then
    case "$TOP" in bridge) points=45;; fold|packer) points=30;; *) exit 2;; esac
fi
for CORNER in TT SS FF; do
    for LOAD in $points; do
        export CORNER LOAD
        report="$TOP.$CORNER.$LOAD.rpt"
        "${OR_BIN:-openroad}" -threads 1 -no_init -exit "$TOP.meter.tcl" > "$report" 2>&1 || {
            tail -12 "$report"
            exit 1
        }
    done
done
