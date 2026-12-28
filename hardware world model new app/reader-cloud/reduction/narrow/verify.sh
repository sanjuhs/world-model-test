#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/narrow-verify.XXXXXXXX")
trap 'rm -rf "$root"' EXIT
cd "$root"
for design in rtl shift_rtl; do
    mkdir "$design"
    (cd "$design"; sh "$src/replay.sh" "$design")
done
python3 -B "$src/test_narrow.py"
