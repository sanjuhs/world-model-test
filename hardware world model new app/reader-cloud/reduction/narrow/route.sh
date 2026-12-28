#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
python3 -B "$src/split.py" "$1" > split.log
# Reuse the baseline floorplan, routing and two repair stages unchanged.
sh "$src/../fold/layout.sh" plain
