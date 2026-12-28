#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export ENDPOINT="$2"
cd "$1/$2"
cp "$root/power.tcl" .
for c in tt ss; do
    LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "power_$c.log" 2>&1
done
