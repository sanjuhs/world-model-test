#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
PDK=${READER_PDK:-/tmp/reader-ics55-v1-cache}
PDK=$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$PDK")
OR_BIN=${OR_BIN:-openroad}
export PDK OR_BIN
python3 -B "$here/../../../reader-prototype/digital/fetch_pdk.py" "$PDK"
root=$(mktemp -d /tmp/activation55.XXXXXXXX)
trap 'rm -rf "$root"' EXIT
cd "$root"
sh "$here/build.sh"
sh "$here/repair.sh"
for build in "$root" "$root/repaired"; do
    cd "$build"
    sh "$here/meter.sh"
    sh "$here/report.sh"
done
python3 -B "$here/collect.py" "$root"
