#!/bin/sh
# Up to three independent physical experiments at a time.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export PDK="${PDK:-${READER_PDK:?Set PDK to an absolute cache path}}"
export OR_BIN="${OR_BIN:-openroad}"
root=$(mktemp -d "${TMPDIR:-/tmp}/phydrive.XXXXXXXX")
echo "Build directory $root"
cd "$root"
mkdir base tx73
(cd base && sh "$src/../build.sh" rx 89 && sh "$src/timing.sh") & a=$!
(cd tx73 && sh "$src/../build.sh" tx 73) & b=$!
wait "$a"; wait "$b"
make_layout() (
    tag=$1
    shift
    mkdir "$tag"
    cd "$tag"
    sh "$src/build.sh" "$@"
    sh "$src/timing.sh"
)
repair() (
    mkdir "h$1"
    cd "h$1"
    sh "$src/hold.sh" "$1"
    sh "$src/timing.sh"
)
simulate() (
    mkdir "run$1"
    cd "run$1"
    sh "$src/replay.sh" "$1"
    cd "../$1"
    sh "$src/power.sh" "$1"
)
make_layout b8 8 102 & a=$!
make_layout b12 12 102 & b=$!
make_layout b16 16 102 & c=$!
wait "$a"; wait "$b"; wait "$c"
make_layout f12-96-24 12 96 24 & a=$!
make_layout f12-102-32 12 102 32 & b=$!
wait "$a"; wait "$b"
make_layout f16-102-24 16 102 24 & a=$!
make_layout f16-98-16 16 98 16 & b=$!
wait "$a"; wait "$b"
repair f16-102-24 & a=$!
repair f16-98-16 & b=$!
repair f12-102-32 & c=$!
wait "$a"; wait "$b"; wait "$c"
simulate b8 & a=$!
simulate b12 & b=$!
simulate b16 & c=$!
wait "$a"; wait "$b"; wait "$c"
simulate f16-102-24 & a=$!
simulate f12-102-32 & b=$!
wait "$a"; wait "$b"
simulate hf16-102-24 & a=$!
simulate hf16-98-16 & b=$!
simulate hf12-102-32 & c=$!
wait "$a"; wait "$b"; wait "$c"
python3 -B "$src/collect.py" "$root"
python3 -B "$src/check.py"
