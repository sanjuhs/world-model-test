#!/bin/sh
# Rebuild in external scratch. Do not put library views or netlists into this folder.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
: "${PDK:?set PDK to the external ICsprout55 H7CR cache}"
export OR_BIN="${OR_BIN:-openroad}" PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d /tmp/gear55.XXXXXXXX)
echo "Build root $work"
cd "$work"
mkdir vectors rtl
(cd vectors;python3 -B "$src/pack.py")
(cd rtl;sh "$src/replay.sh" rtl)
for n in 15 30 60;do
    mkdir "g$n"
    (
        cd "g$n"
        sh "$src/layout.sh" 55 "$n"
        sh "$src/replay.sh" gate
        sh "$src/late.sh"
        sh "$src/screen.sh"
        sh "$src/input.sh"
        sh "$src/bank.sh"
    )
done
python3 -B "$src/collect.py" "$work"
python3 -B "$src/test_gear.py"
