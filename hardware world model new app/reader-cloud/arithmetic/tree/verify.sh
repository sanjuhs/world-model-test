#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/verifytree.XXXXXXXX")
trap 'rm -rf "$root"' EXIT
cd "$root"
for v in 2 3 4 2f; do
    mkdir "$v"
    (cd "$v"; sh "$src/rtl.sh" "$v"; sh "$src/basis.sh" "$v")
done
python3 -B "$src/test_tree.py"
