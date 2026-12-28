#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
cd "$1"
cp "$root/refine.tcl" "$root/extra.tcl" "$root/io.tcl" .
cp opt.odb base.odb
"$OR_BIN" -threads 1 -no_init -exit refine.tcl > refine.log 2>&1
point=0.025
if [ "$2" -ge 32 ]; then
    "$OR_BIN" -threads 1 -no_init -exit extra.tcl > extra.log 2>&1
    point=0.010
fi
cp "pass$point.odb" opt.odb
cp "pass$point.v" gates.v
"$OR_BIN" -threads 1 -no_init -exit io.tcl > io.log 2>&1
sh "$root/check.sh" "$1" "$2"
