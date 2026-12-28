#!/bin/sh
set -eu
cd "$(dirname "$0")"
sh grouped/verify.sh
sh tree/verify.sh
(cd splice && python3 -B -m unittest -v test_joined)
python3 -B -m unittest -v test_compare
