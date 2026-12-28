#!/bin/sh
# Rebuild with an existing pinned PDK cache. Each stage runs 3 jobs at most.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export PDK="${PDK:-${READER_PDK:?Set PDK or READER_PDK to an absolute cache path}}"
export OR_BIN="${OR_BIN:-openroad}"
root=$(mktemp -d "${TMPDIR:-/tmp}/hop55.XXXXXXXX")
echo "Scratch $root"
one() (
  width=$1
  kind=$2
  d=$root/$3$width
  mkdir "$d"
  cd "$d"
  sh "$src/layout.sh" "$width" "$kind"
  cd repaired
  sh "$src/replay.sh" "$width" gates
  if [ "$kind" = base ];then
    cp "$src/measure.tcl" .
    set -- "$PDK"/liberty/*_ss_*lib
    FF=200 LIB="$1" "$OR_BIN" -threads 1 -no_init -exit measure.tcl > ss.200.log 2>&1
  else
    sh "$src/measure.sh"
    if [ "$kind" = split ];then sh "$src/inspect.sh";fi
  fi
)
for build in base prefix split; do
  case "$build" in base) prefix="" ;; prefix) prefix=p ;; split) prefix=s ;; esac
  pids=""
  for w in 32 64 65;do
    one "$w" "$build" "$prefix" > "$root/$prefix$w.log" 2>&1 &
    pids="$pids $!"
  done
  status=0
  for pid in $pids;do wait "$pid" || status=1; done
  [ "$status" = 0 ] || { echo "Review $build logs in $root";exit 1; }
  echo "Finished $build"
done
python3 -B "$src/collect.py" "$root"
(cd "$root/s65/repaired" && sh "$src/pins.sh")
python3 -B "$src/leads.py" "$root"
sh "$src/verify.sh"
