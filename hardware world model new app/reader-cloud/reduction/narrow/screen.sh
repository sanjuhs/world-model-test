#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cd repaired/fix
sh "$src/replay.sh" "$1" > replay.txt || { tail -10 replay.txt; exit 1; }
tail -5 replay.txt
sh "$src/measure.sh" "$1"
