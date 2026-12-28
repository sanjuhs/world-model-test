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
(cd stream/clocked && python3 -B -m unittest -v test_clocked)
(cd activation/storage/controller/loads && python3 -B -m unittest -v test_loads)
(cd activation/storage/address && python3 -B schedule.py)
(cd activation/storage/ownership && python3 -B -m unittest -v test_owners)
sh activation/storage/compact/verify.sh
python3 -B activation/storage/compact/sta.py
sh activation/storage/issued/verify.sh
sh reduction/verify.sh

sh arithmetic/verify.sh
sh direct/verify.sh
(cd idle-reader && python3 -B -m unittest -v test_idle test_system_rx)
sh predictive/verify.sh
python3 -B arithmetic/tree/boundary.py
python3 -B predictive/activation/test_activation.py
python3 -B predictive/reader/test_reader.py
sh acceptance/verify.sh
sh cadence/verify.sh
python3 -B cadence/test_cost.py
python3 -B storage-service/test_service.py
python3 -B storage-service/rail/test_rail.py
python3 -B distribution/verify.py
python3 -B translation/test_translation.py
python3 -B integration/test_balance.py
sh striped/verify.sh
python3 -B resident/test_resident.py
python3 -B resident/test_pace.py
python3 -B resident/test_macro.py
