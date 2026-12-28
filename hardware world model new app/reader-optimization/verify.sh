#!/bin/sh
# Run offline checks with Python and the existing experiment dependencies.
set -eu
cd "$(dirname "$0")"
python3 -m unittest -v test_system
(cd analog && python3 -m unittest -v test_sweep)
(cd digital && python3 -m unittest -v test_reports)
(cd compute && python3 -m unittest -v test_dot)
(cd buffer && python3 buffer.py --check)
