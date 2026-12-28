#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
base="$src/../../stream/clocked"
python3 -B "$src/split.py" "$1" > split.log
sh "$base/route.sh" plain
cd repaired
sh "$base/hold.sh"
cd fix
sh "$base/screen.sh"
