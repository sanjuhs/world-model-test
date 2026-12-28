#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/meter.tcl" .
if [ "${1%buf}" = tx ]; then
    export TOP=tx REPLAY=../check_base
    if [ "$1" = txbuf ];then export REPLAY=../check_txbuf;fi
    loads="2 5 20 45 100"
else
    export TOP=rx REPLAY="../check_$1"
    loads="30 20 45 100"
fi
for c in SS FF TT; do
    for cap in $loads; do
        if [ "$c" = TT ];then test -s "$REPLAY/quantized_196.vcd";fi
        CORNER="$c" LOAD="$cap" "$OR_BIN" -threads 1 -no_init -exit meter.tcl > "$c.$cap.rpt" 2>&1 ||
            { tail -8 "$c.$cap.rpt";exit 1; }
        echo "$c $cap"
        grep -E '^worst slack|^Total' "$c.$cap.rpt"|head -4
    done
done
