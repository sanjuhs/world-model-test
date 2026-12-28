#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export ENDPOINT=$1 RUN=$2
cp "$src/power.tcl" .
for c in tt ss ff;do
    LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$c.power" 2>&1 || { tail -10 "$c.power";exit 1; }
    echo "$ENDPOINT $RUN $c"
    grep '^Total' "$c.power"|head -5
done
