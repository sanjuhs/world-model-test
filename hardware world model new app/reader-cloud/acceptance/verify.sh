#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
python3 -B "$src/evidence.py"
python3 -B "$src/price.py"
python3 -B "$src/check.py"
