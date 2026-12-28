#!/bin/sh
set -eu
cd "$(dirname "$0")"
# Models are cached outside the repository by the pinned analog loader.
for build in cells channel sensitivity array_replay tap encoded budget test_translation
do
    python3 -B "$build.py"
done
if [ -n "${CHECK_BASE:-}" ]; then
    python3 -B verify_gate.py "$CHECK_BASE"
fi
