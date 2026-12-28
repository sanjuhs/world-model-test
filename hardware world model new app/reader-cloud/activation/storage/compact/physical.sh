#!/bin/sh
# Keep both builds and reports in fresh scratch for power replay.
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
: "${PDK:?Set PDK to the external ICsprout55 cache}"
export OR_BIN="${OR_BIN:-openroad}"
export PYTHONDONTWRITEBYTECODE=1
root=$(mktemp -d /tmp/compact55.XXXXXXXX)
echo "Build tree $root"
cd "$root"
sh "$here/build.sh"
cd repaired
sh "$here/early.sh"
for dir in "$root/repaired" "$root/repaired/early"; do
    (
        mkdir "$dir/sta"
        cd "$dir/sta"
        sh "$here/probe.sh" "$dir"
        GATES="$dir/gates.v" sh "$here/verify.sh"
    )
done
python3 -B "$here/sta.py" "$root/repaired"
