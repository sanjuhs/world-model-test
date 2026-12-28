#!/bin/sh
set -eu
cd "$(dirname "$0")"
(cd route && python3 -B validate.py && python3 -B test_route.py)
python3 -B activation/test_activation.py
sh packing/verify.sh
python3 -B test_direct.py
python3 -B test_attention.py
