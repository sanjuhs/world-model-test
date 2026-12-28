#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
drive="$src/../reduction/phy/drive"
tag=$1
mkdir "run$tag"
(cd "run$tag";sh "$drive/replay.sh" "$tag" > gate.log 2>&1)
(cd "$tag";sh "$drive/power.sh" "$tag" > power.log 2>&1)
(cd "run$tag";sh "$drive/../faults.sh" "$tag" > rejects.log 2>&1)
