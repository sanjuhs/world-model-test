#!/bin/sh
# Supply the external READER_PDK and optionally OR_BIN.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export OR_BIN="${OR_BIN:-openroad}"
: "${READER_PDK:?Path to ICsprout55 views required}"
work=$(mktemp -d /tmp/reader-ddr.XXXXXX)
echo "Scratch directory $work"
build_case() (
    d="$work/${1}_${3}"
    sh "$root/build.sh" "$d" "$1" "$2" "$3"
    sh "$root/test.sh" "$d" "$1" > "$d/check.log"
    (cd "$d"; python3 "$root/audit.py" "$3" > audit.log)
    sh "$root/evaluate.sh" "$d" > "$d/eval.log"
)
build_case 16 90 1 & a=$!
build_case 32 125 1 & b=$!
build_case 32 127 0 & c=$!
build_case 64 175 1 & d=$!
wait "$a"
wait "$b"
wait "$c"
wait "$d"
sh "$root/io.sh" "$work/32_1"
sh "$root/io.sh" "$work/32_0"
sh "$root/eco.sh" "$work"
python3 "$root/collect.py" "$work"
python3 -B "$root/test_reports.py"
