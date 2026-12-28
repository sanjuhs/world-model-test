#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
python3 "$root/activity.py" "$1"
cd "$1"
cp "$root/power.tcl" .
for c in tt ss; do
    LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit power.tcl > "$c.log" 2>&1
done
