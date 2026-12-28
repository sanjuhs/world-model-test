#!/bin/sh
# Rebuild both receiver floorplans and shared TX with cached vendor files.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export PDK="${PDK:-${READER_PDK:?Set PDK to an absolute cache path}}"
export OR_BIN="${OR_BIN:-openroad}"
root=$(mktemp -d "${TMPDIR:-/tmp}/readerphy.XXXXXXXX")
echo "Build directory $root"
cd "$root"
make_endpoint() (
    mkdir "$1$2"
    cd "$1$2"
    sh "$src/build.sh" "$1" "$2"
    sh "$src/timing.sh" "$1"
)
replay() (
    mkdir "run$1"
    cd "run$1"
    sh "$src/replay.sh" "$1"
    python3 -B "$src/clip.py" .
    sh "$src/faults.sh" "$1"
)
make_endpoint tx 73 & a=$!
make_endpoint rx 89 & b=$!
make_endpoint rx 96 & c=$!
wait "$a"; wait "$b"; wait "$c"
replay rx89 & a=$!
replay rx96 & b=$!
wait "$a"; wait "$b"
(cd tx73 && sh "$src/power.sh" tx runrx89) & a=$!
(cd rx89 && sh "$src/power.sh" rx runrx89) & b=$!
(cd rx96 && sh "$src/power.sh" rx runrx96) & c=$!
wait "$a"; wait "$b"; wait "$c"
python3 -B "$src/collect.py" "$root"
python3 -B "$src/check.py"
