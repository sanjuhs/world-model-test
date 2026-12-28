#!/bin/sh
set -eu
: "${PDK:?Set PDK to extracted ICsprout55 directory}" "${OR_BIN:?Set OR_BIN to OpenROAD executable}"
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/reduced55.XXXXXXXX")
echo "Scratch $root"
cd "$root"
mkdir gated rtl shift_rtl full full20 shift_control
for i in rtl shift_rtl; do
    (cd "$i"; sh "$src/replay.sh" "$i" > replay.txt)
done
(cd gated; sh "$src/synth.sh")
(cd shift_control; sh "$src/synth.sh" shift)
(cd full; sh "$src/../fold/synth.sh" gated; sh "$src/../fold/layout.sh" 16) &
pids=$!
for i in 8 16; do
    (cp -R gated "split$i"; cd "split$i"; sh "$src/route.sh" "$i") &
    pids="$pids $!"
done
status=0
for p in $pids; do wait "$p" || status=1; done
[ "$status" = 0 ] || exit "$status"
sh "$src/screens.sh"
(cd full20; sh "$src/../fold/synth.sh" gated; sh "$src/../fold/layout.sh" 20; sh "$src/screen.sh" full)
sh "$src/shift.sh"
sh "$src/handoff.sh"
python3 -B "$src/extract.py" "$root" --handoff
python3 -B "$src/eligibility.py"
python3 -B "$src/test_narrow.py"
