#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$1"
cp "$root/handoff.tcl" .
for c in tt ss; do
    LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit handoff.tcl > "handoff_$c.log" 2>&1
done
