#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export ENDPOINT=$1
cp "$src/timing.tcl" .
for c in ff tt ss;do
    LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit timing.tcl > "$c.sta" 2>&1 || { tail -8 "$c.sta";exit 1; }
    echo "$ENDPOINT $c"
    grep -E '^worst slack' "$c.sta" |head -2
done
