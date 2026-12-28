#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
: "${PDK:?Set PDK to an ICsprout55 installation with liberty/ and ics55_LLSC_H7CR.v}"
: "${OR_BIN:?Set OR_BIN to the OpenROAD executable}"
export READER_PDK=$PDK
out=$(mktemp -d /tmp/rxidle.XXXXXXXX)
echo "Scratch $out"
cd "$out"
mkdir tx73
(cd tx73;sh "$src/../reduction/phy/build.sh" tx 73)
tail -n +2 "$src/cases.csv" | tr ',' ' ' | xargs -P "${JOBS:-3}" -n 6 sh "$src/variant.sh"
awk -F, '$6==1{print "h" $1}' "$src/cases.csv" | xargs -P "${JOBS:-3}" -n 1 sh "$src/measure.sh"
python3 -B "$src/collect.py" "$out"
python3 -B "$src/test_idle.py"
