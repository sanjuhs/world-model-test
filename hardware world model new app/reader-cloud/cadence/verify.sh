#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
python3 -B "$src/check.py"
python3 -B "$src/sinks.py"
if [ "${1:-}" = --full ];then
    python3 -B "$src/validate_slots.py"
    python3 -B "$src/validate_chain.py"
    python3 -B "$src/schedule.py"
fi
