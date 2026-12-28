#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
sh "$src/../fold/synth.sh" gated
python3 -B "$src/drive.py"
cat "$src/bridge.sdc" >> fold.sdc
sh "$src/../fold/layout.sh" 16
cd repaired/fix
sh "$src/../fold/replay.sh" gates > checked.log
