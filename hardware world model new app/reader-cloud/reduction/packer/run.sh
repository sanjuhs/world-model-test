#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export PDK="${PDK:-${READER_PDK:?Set PDK to an absolute cache path}}"
export OR_BIN="${OR_BIN:-openroad}"
root=$(mktemp -d "${TMPDIR:-/tmp}/packer55.XXXXXXXX")
echo "Build directory $root"
if [ -z "${HOP:-}" ];then
    mkdir "$root/hop"
    (cd "$root/hop" && sh "$src/../hop/layout.sh" 65 split)
    export HOP="$root/hop/repaired"
fi
for kind in main tree;do
    mkdir "$root/$kind"
    cd "$root/$kind"
    sh "$src/layout.sh" 16 "$kind"
    cd repaired
    sh "$src/replay.sh" gates
    sh "$src/measure.sh"
    if [ "$kind" = tree ];then
       sh "$src/arrival.sh"
       sh "$src/pins.sh"
    fi
done
python3 -B "$src/collect.py" "$root"
sh "$src/verify.sh"
