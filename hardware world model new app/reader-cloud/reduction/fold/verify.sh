#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
python3 -B - "$src" <<'PY'
from pathlib import Path
import subprocess, sys, tempfile
with tempfile.TemporaryDirectory(prefix='fold_rtl_') as d:
    subprocess.run(['sh',str(Path(sys.argv[1])/'replay.sh')],cwd=d,check=True)
PY
