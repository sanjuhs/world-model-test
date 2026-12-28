#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/bridge.tcl" .
export TOP=bridge
for c in TT SS FF;do
    CORNER="$c" "$OR_BIN" -threads 1 -no_init -exit bridge.tcl > "$c.bridge" 2>&1 || { tail -8 "$c.bridge"; exit 1; }
done
