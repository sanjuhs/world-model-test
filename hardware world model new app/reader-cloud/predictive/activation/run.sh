#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
: "${ASAP:?set ASAP to the absolute external cache directory}"
export OR_BIN="${OR_BIN:-openroad}" PYTHONDONTWRITEBYTECODE=1
python3 -B "$src/../setup.py" "$ASAP"
work=$(mktemp -d /tmp/pact.XXXXXXXX)
echo "Temporary run directory $work"
cd "$work"
sh "$src/layout.sh"
sh "$src/screen.sh" & pid=$!
sh "$src/replay.sh"
wait "$pid"
sh "$src/power.sh"
python3 -B "$src/collect.py" "$work"
python3 -B "$src/links.py"
python3 -B "$src/test_activation.py"
