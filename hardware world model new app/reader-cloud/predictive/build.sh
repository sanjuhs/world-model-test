#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
: "${ASAP:?absolute path to a new external cache}"
python3 -B "$src/setup.py" "$ASAP"
for top in stream fold packer bridge; do
    (
      mkdir -p "$ASAP/net/$top"
      cd "$ASAP/net/$top"
      python3 -B "$src/map.py" "$top"
      python3 -B "$src/split.py" "$top"
    )
done
sh "$src/physical/run.sh"
