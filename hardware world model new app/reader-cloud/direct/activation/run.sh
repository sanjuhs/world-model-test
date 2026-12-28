#!/bin/sh
# Rebuild both controller variants in independent scratch directories.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export PDK="${PDK:?Use an external absolute ICsprout55 cache path}"
export OR_BIN="${OR_BIN:-openroad}"
export PYTHONDONTWRITEBYTECODE=1
root=$(mktemp -d /tmp/one-reader.XXXXXXXX)
echo "Scratch $root"
cd "$root"
python3 -B "$src/stimulus.py"
one() (
    set -eu
    mkdir "b$1";cd "b$1"
    sh "$src/build.sh" "$1" "$2"
    cd repaired
    sh "$src/screen.sh" > checks.log
    sh "$src/replay.sh" "$1" > replay.log
    sh "$src/power.sh" > powers.log
)
for branch in plain driven;do
    mkdir "$root/$branch"
    cd "$root/$branch"
    cp ../take*.hex .
    jobs=""
    for n in 1 2 4; do
        one "$n" "$branch" > "$n.log" 2>&1 &
        jobs="$jobs $!"
    done
    rc=0
    for pid in $jobs; do wait "$pid" || rc=1; done
    if [ "$rc" = 1 ]; then echo "Review $PWD";exit 1;fi
    python3 -B "$src/collect.py" "$PWD" "--$branch" "$@"
done
python3 -B "$src/finite.py" "$@"
if [ -n "${ARCHIVES:-}" ]; then python3 -B "$src/pins.py" "$ARCHIVES" "$@";fi
python3 -B "$src/test_activation.py"
