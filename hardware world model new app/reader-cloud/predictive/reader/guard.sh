#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/guard.tcl" .
export TOP=rx
for c in TT SS FF;do
    CORNER="$c" "$OR_BIN" -threads 1 -no_init -exit guard.tcl > "$c.guard" 2>&1 || { tail -8 "$c.guard"; exit 1; }
done
