#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir paired
cd paired
ln -s ../gates.v .
ln -s ../opt.odb .
cp ../window/fold.sdc .
sh "$src/replay.sh" paired > checks.txt || { tail -5 checks.txt; exit 1; }
sh "$src/measure.sh" > power.txt
head -8 power.txt
