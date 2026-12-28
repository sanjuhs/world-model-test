#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$here/calendar_checks.py"
nice -n 12 python3 -B "$here/sweep.py" "$@"
python3 -B "$here/test_rail.py"
