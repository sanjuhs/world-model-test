#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
sh "$src/exact.sh"
python3 -B "$src/check.py"
