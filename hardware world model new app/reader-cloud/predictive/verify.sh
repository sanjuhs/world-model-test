#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -B physical/test_physical.py
python3 -B replay/test_replay.py
python3 -B test_cluster.py
