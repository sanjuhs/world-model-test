#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
drive="$src/../reduction/phy/drive"
name=$1
shift
mkdir "$name" "h$name"
if [ "$name" = base ];then
    (cd base;sh "$drive/build.sh" 16 102 24 > layout.log 2>&1)
else
    (cd "$name";sh "$src/layout.sh" "$@" > layout.log 2>&1)
fi
(cd "h$name";sh "$drive/hold.sh" "$name";sh "$drive/timing.sh" > timing.log)
if [ "$name" != base ];then (cd "h$name";sh "$src/icg.sh");fi
