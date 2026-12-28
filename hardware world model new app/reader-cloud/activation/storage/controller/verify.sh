#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d /tmp/controller-rtl.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
cd "$work"
for test in "$here/../pack.v" "$here/ring.v"; do
    cat "$here/feeder.v" "$test" > feeder.v
    sh "$here/meter.sh" rtl
done
cd "$here"
python3 -B -m unittest -v test_group test_budget
