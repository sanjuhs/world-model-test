#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/inspect.tcl" .
for c in tt ss ff;do
  set -- "$PDK"/liberty/*_${c}_*lib
  LIB="$1" "$OR_BIN" -threads 1 -no_init -exit inspect.tcl > "$c.early" 2>&1 || { tail -15 "$c.early"; exit 1; }
  echo "$c"
  grep -E '^worst slack|^EARLY' "$c.early"
done
