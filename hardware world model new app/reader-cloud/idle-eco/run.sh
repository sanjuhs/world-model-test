#!/bin/sh
# Optional arguments are complete prior digital and checker scratch directories.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export OR_BIN="${OR_BIN:-openroad}"
: "${READER_PDK:?Path to ICsprout55 PDK}"
d=$(mktemp -d /tmp/quarter-idle.XXXXXX)
printf 'Scratch directory %s\n' "$d"
if [ "$#" = 0 ]; then
    sh "$root/../digital/build.sh" "$d/base_layout" tx 73 & a=$!
    sh "$root/../digital/build.sh" "$d/base_layout" rx 70 & b=$!
    sh "$root/../digital/check/build.sh" "$d/integrity" & c=$!
    wait "$a"; wait "$b"; wait "$c"
    set -- "$d/base_layout" "$d/integrity"
fi
[ "$#" = 2 ] || exit 2
sh "$root/setup.sh" "$d" "$1" "$2"
sh "$root/nine.sh" "$d" > "$d/nine.log"
python3 -B "$root/clip.py" "$d" > "$d/audit.log"
sh "$root/measure.sh" "$d" idle idle
sh "$root/measure.sh" "$d" "random quantized" nine
python3 -B "$root/report.py" "$d" idle
python3 -B "$root/report.py" "$d" nine
python3 -B "$root/report.py"
