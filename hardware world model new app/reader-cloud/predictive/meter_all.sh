#!/bin/sh
# Run from fresh replay scratch with ROUTES and ASAP absolute.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir -p meter
for which in routed local; do
    pids=''
    for top in stream fold packer bridge; do
        if [ "$which" = local ] && [ "$top" = stream ]; then continue; fi
        (
          replay="$PWD/$which/$top"
          design="$ROUTES/$top"
          if [ "$which" = local ]; then
              export SHORT=1
              design="$design/local"
              cd local
          else
              unset SHORT
              cd meter
          fi
          sh "$src/meter.sh" "$top" "$design" "$replay"
        ) &
        pids="$pids $!"
    done
    rc=0
    for pid in $pids; do wait "$pid" || rc=1; done
    [ "$rc" = 0 ] || exit 1
done
sh "$src/pulse.sh" "$ROUTES"
python3 -B "$src/collect.py" "$PWD"
python3 -B "$src/load_check.py" "$PWD"
