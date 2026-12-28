#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/hop-check.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
for width in 32 64 65;do
  for kind in base prefix;do
    sh "$src/replay.sh" "$width" "$kind" >> rtl.log
  done
done
python3 -B "$src/check.py" rtl.log
