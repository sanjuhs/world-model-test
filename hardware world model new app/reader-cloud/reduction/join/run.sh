#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export PDK="${PDK:-${READER_PDK:?Set PDK to an absolute cache path}}"
export OR_BIN="${OR_BIN:-openroad}"
root=$(mktemp -d "${TMPDIR:-/tmp}/foldjoin.XXXXXXXX")
echo "Build directory $root"
cd "$root"
mkdir base driver
if [ -z "${FOLD:-}" ];then
    mkdir fold
    (
        cd fold
        sh "$src/../fold/synth.sh" gated
        sh "$src/../fold/layout.sh" 16
        cd repaired/fix
        sh "$src/../fold/replay.sh" gates > checked.log
    )
    FOLD="$root/fold/repaired/fix"
fi
if [ -z "${PACKER:-}" ];then
    mkdir packer
    (cd packer && sh "$src/../packer/layout.sh" 16 tree)
    export PACKER="$root/packer/repaired"
fi
sh "$src/sink.sh"
(cd base && sh "$src/measure.sh" "$FOLD")
(cd driver && sh "$src/driver.sh" && sh "$src/measure.sh" "$PWD/repaired/fix")
python3 -B "$src/collect.py" "$root"
python3 -B "$src/check.py"
