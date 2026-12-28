#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python3 cloud/verify.py
for dir in analog stream overlap; do
  (cd "$dir" && python3 -m unittest discover -v)
done
python3 -m unittest -v test_system
sh digital/rtl.sh
sh digital/check/rtl.sh
sh stream/verify.sh
