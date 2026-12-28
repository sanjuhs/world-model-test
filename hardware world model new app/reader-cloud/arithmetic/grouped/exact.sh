#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/groupexact.XXXXXXXX")
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$work"' EXIT
cd "$work"
for variant in TABLE BOOTH RADIX;do
    iverilog -g2012 "-D$variant" -o exact -s exact "$src/grouped.v" "$src/exact.sv"
    echo "$variant"
    vvp ./exact
done
