#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d /tmp/finite-replay.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
for design in eleven compact; do
    mkdir "$tmp/$design"
    cd "$tmp/$design"
    if [ -n "${ARCHIVES:-}" ]; then python3 -B "$src/model.py" "$ARCHIVES"; fi
    sh "$src/replay.sh" rtl "$design"
done
cd "$src"
python3 -B -m unittest -v test_player
