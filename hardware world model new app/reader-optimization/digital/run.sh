#!/bin/sh
# Usage: READER_PDK=/external/ics55 OR_BIN=openroad sh run.sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export OR_BIN="${OR_BIN:-openroad}"
: "${READER_PDK:?Set READER_PDK to the external PDK path}"
work=$(mktemp -d /tmp/reader-wide.XXXXXX)
printf "Scratch directory %s\n" "$work"
build() (
    export SIDE="$2"
    sh "$root/prepare.sh" "$work/$1" "$1"
    sh "$root/finish.sh" "$work/$1" "$1"
)
build 16 95 & p16=$!
build 32 128 & p32=$!
build 64 183 & p64=$!
wait "$p16"
wait "$p32"
wait "$p64"
python3 "$root/collect.py" "$work/16" "$work/32" "$work/64"
