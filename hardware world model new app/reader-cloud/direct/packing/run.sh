#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
ref=$src/../../reduction/packer
export PDK="${PDK:-${READER_PDK:?Set PDK to an absolute cache path}}"
export OR_BIN="${OR_BIN:-openroad}"
root=$(mktemp -d "${TMPDIR:-/tmp}/pack24.XXXXXXXX")
echo "Build directory $root"
if [ -z "${HOP:-}" ];then
    mkdir "$root/hop"
    (cd "$root/hop" && sh "$ref/../hop/layout.sh" 65 split)
    export HOP="$root/hop/repaired"
fi
cd "$root"
sh "$src/layout.sh" 16
cd repaired
sh "$src/replay.sh" gates
sh "$ref/pins.sh" & a=$!
sh "$ref/arrival.sh" & b=$!
sh "$ref/measure.sh" & c=$!
wait "$a";wait "$b";wait "$c"
sh "$src/periods.sh"
python3 -B "$src/collect.py" "$root"
python3 -B "$src/wiring.py"
sh "$src/verify.sh"
