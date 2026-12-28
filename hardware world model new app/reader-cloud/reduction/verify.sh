#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
(cd precision && python3 -B -m unittest -v test_reduce)
sh hop/verify.sh
sh fold/verify.sh
python3 -B join/check.py
(cd packer && sh verify.sh)
(cd fold && python3 -B -m unittest -v test_fold)
(cd order && python3 -B -m unittest -v test_order)
(cd banks && python3 -B -m unittest -v test_banks)
(cd path && python3 -B -m unittest -v test_path)
python3 -B check_network.py
python3 -B replay.py
python3 -B -m unittest -v test_network
(cd fixed && python3 -B verify.py && python3 -B -m unittest -v test_fixed)
python3 -B phy/check.py
python3 -B phy/drive/check.py
sh narrow/verify.sh
(cd samples && python3 -B -m unittest -v test_sample)
sh handoff/verify.sh
(cd splice && python3 -B -m unittest -v test_splice)
