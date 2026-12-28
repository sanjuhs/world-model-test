#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python3 cloud/verify.py
for dir in analog stream overlap bridge-eco; do
  (cd "$dir" && python3 -m unittest discover -v)
done
python3 -m unittest -v test_system test_followup test_margins test_gate test_draft
(cd cache-study && python3 -m unittest -v test_cache test_tile)
python3 idle-eco/report.py
sh digital/rtl.sh
sh digital/check/rtl.sh
sh stream/verify.sh
sh bridge-eco/verify.sh
sh bridge-eco/reset.sh
sh activation/verify.sh
(cd activation && python3 -m unittest -v test_price)
(cd activation/physical && python3 -m unittest -v test_physical)
(cd activation/storage && python3 replay.py --check && python3 -m unittest -v test_service)
sh activation/storage/controller/verify.sh
(cd cache-study/precision && python3 -m unittest -v test_precision)
