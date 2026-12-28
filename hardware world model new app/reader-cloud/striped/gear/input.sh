#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cp "$src/input.tcl" .
for c in tt ss ff;do
    for n in 1 15;do
        file=$c.$n.data
        N=$n LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit input.tcl > "$file" 2>&1 || { tail -12 "$file";exit 1; }
    done
done
