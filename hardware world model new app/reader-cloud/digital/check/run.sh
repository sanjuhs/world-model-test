#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export OR_BIN="${OR_BIN:-openroad}"
: "${READER_PDK:?Path to external ICsprout55 PDK}"
d=$(mktemp -d /tmp/trailer-eda.XXXXXX)
echo "Scratch directory $d"
sh "$root/build.sh" "$d"
sh "$root/test.sh" "$d" rtl > "$d/rtl.log"
sh "$root/test.sh" "$d" gate > "$d/gate.log"
sh "$root/power.sh" "$d"
sh "$root/handoff.sh" "$d"
python3 -B "$root/report.py" "$d"
