#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export ENGINE=$PWD
ref=$src/../../reduction
mkdir pins paired
(cd pins && sh "$ref/handoff/pins.sh") & a=$!
(cd paired && cp "$FOLD/gates.v" . && sh "$ref/fold/replay.sh" paired > paired.log) & b=$!
sed 's/read_sdc stream.sdc/read_sdc both.sdc/' meter.tcl > wide.tcl
for c in tt ss ff;do
    set -- "$PDK"/liberty/*_${c}_*lib
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit wide.tcl > "$c.wide" 2>&1 || { tail -5 "$c.wide";exit 1; }
done
wait "$a";wait "$b"
