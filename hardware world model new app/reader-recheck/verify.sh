#!/bin/sh
# Recheck archived results without downloading models or generating new EDA outputs.
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python3 test_study.py
(cd analog && python3 -m unittest -v test_link)
(cd coding && python3 -m unittest -v test_coding)
(cd digital && python3 test_reports.py)
