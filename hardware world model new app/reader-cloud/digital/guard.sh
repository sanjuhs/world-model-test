#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export ENDPOINT=rx
cd "$1/rx"
cp "$root/guard.tcl" .
for c in tt ss; do
    LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit guard.tcl > "guard_$c.log" 2>&1
done
