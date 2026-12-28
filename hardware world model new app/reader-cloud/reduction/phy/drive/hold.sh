#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export ENDPOINT=rx
cp "../$1/reader.sdc" .
cat reader.sdc "$src/hold.sdc" > hold.sdc
for c in tt ss ff;do ln -s "$PDK"/liberty/*_${c}_*lib "$c.lib";done
sed -e "s|read_db opt.odb|read_db ../$1/ss_opt.odb|" -e 's/read_sdc reader.sdc/read_sdc hold.sdc/'     -e 's/-hold_margin 0.015/-hold_margin 0.022/' "$src/../../../digital/ss_opt.tcl" > hold.tcl
LIB=ss.lib "$OR_BIN" -threads 1 -no_init -exit hold.tcl > repair.log 2>&1 || { tail -9 repair.log;exit 1; }
grep -E '^Design area|^worst slack' repair.log
