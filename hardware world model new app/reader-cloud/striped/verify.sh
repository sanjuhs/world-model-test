#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -B paths/verify.py
python3 -B gear/test_gear.py
python3 -B link/test_link.py
python3 -B loop.py
python3 -B test_striped.py
python3 -B clock/verify.py
python3 -B test_clocked.py
python3 -B test_floors.py
python3 -B link/fast/test_fast.py
python3 -B link/aperture/test_aperture.py
