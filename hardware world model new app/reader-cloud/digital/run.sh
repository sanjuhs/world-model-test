#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export OR_BIN="${OR_BIN:-openroad}"
: "${READER_PDK:?Path to external ICsprout55 PDK}"
d=$(mktemp -d /tmp/quarter-eda.XXXXXX)
echo "Scratch directory $d"
sh "$root/build.sh" "$d" tx 73 & a=$!
sh "$root/build.sh" "$d" rx 70 & b=$!
sh "$root/rtl.sh" > "$d/rtl.log"
wait "$a"
wait "$b"
sh "$root/ports.sh" "$d" tx & a=$!
sh "$root/ports.sh" "$d" rx & b=$!
sh "$root/gate.sh" "$d" > "$d/gate.log"
python3 -B "$root/activity.py" "$d" > "$d/audit.log"
wait "$a"
wait "$b"
sh "$root/power.sh" "$d" tx & a=$!
sh "$root/power.sh" "$d" rx & b=$!
sh "$root/guard.sh" "$d"
wait "$a"
wait "$b"
python3 -B "$root/collect.py" "$d"
python3 -B "$root/test_reports.py"
