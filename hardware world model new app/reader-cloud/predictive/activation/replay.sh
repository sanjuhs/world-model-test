#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export ISS="$src/../../activation/storage/issued" TOP=compact
python3 -B "$src/../replay/views.py" > models.log
# Retain the issued controller's workload, finite gate checks and exact VCD cut.
sed -e 's|^src=.*|src="$ISS"|' -e 's|lib="$PDK/ics55_LLSC_H7CR.v"|lib="functional.v"|' "$ISS/replay.sh" > finite.sh
sh finite.sh gate compact
