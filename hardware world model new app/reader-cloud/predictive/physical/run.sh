#!/bin/sh
# Run after the four independent synthesis and split steps.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
: "${ASAP:?absolute platform cache}"
export OR_BIN="${OR_BIN:-openroad}"
net=${NET_ROOT:-"$ASAP/net"}
root=$(mktemp -d "${TMPDIR:-/tmp}/rvtroute.XXXXXXXX")
echo "Build directory $root"
pids=''
for top in bridge fold stream packer;do
    mkdir "$root/$top"
    (
        cd "$root/$top"
        TOP="$top" NETLIST="$net/$top/mapped.v" sh "$src/layout.sh"
    ) &
    pids="$pids $!"
done
status=0
for p in $pids;do wait "$p" || status=1;done
if [ "$status" != 0 ];then exit 1;fi
python3 -B "$src/reduce.py" "$root"
python3 -B "$src/handoff.py"
python3 -B "$src/test_physical.py"
