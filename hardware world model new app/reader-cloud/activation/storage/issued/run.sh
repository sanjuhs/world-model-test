#!/bin/sh
# Pin input views, regenerate the physical controller and replay every design.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
PDK=${READER_PDK:-/tmp/reader-ics55-v1-cache}
PDK=$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$PDK")
OR_BIN=${OR_BIN:-openroad}
export PDK OR_BIN PYTHONDONTWRITEBYTECODE=1
python3 -B "$src/../../../../reader-prototype/digital/fetch_pdk.py" "$PDK"
root=$(mktemp -d /tmp/issued.XXXXXXXX)
trap 'rm -rf "$root"' EXIT
eleven() (
    set -e
    mkdir "$root/p$1"
    cd "$root/p$1"
    sh "$src/build.sh" "$1"
    mkdir final
    cd final
    cp ../repaired/opt.odb ../repaired/gates.v .
    sh "$src/replay.sh" gate
    sh "$src/screen.sh"
)
eleven 8 & a=$!
eleven 16 & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if [ "$rc" = 1 ]; then exit 1; fi
mkdir "$root/tiny"
cd "$root/tiny"
sh "$src/../compact/build.sh"
cd repaired
sh "$src/../compact/early.sh"
for level in compact early; do
    mkdir "$root/$level"
    rev="$root/tiny/repaired"
    if [ "$level" = early ]; then rev="$rev/early"; fi
    cd "$root/$level"
    cp "$rev/opt.odb" "$rev/gates.v" .
    sh "$src/replay.sh" gate compact
    sh "$src/screen.sh" compact
done
python3 -B "$src/collect.py" "$root"
python3 -B "$src/player.py"
sh "$src/verify.sh"
