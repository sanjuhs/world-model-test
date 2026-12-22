#!/bin/bash
# This local queue has an explicit end time. On restart completed stages are skipped.
set -e
cd "$(dirname "$0")/.."
deadline="$1"
mkdir -p positive_lab/runs
for seed in 101 202 303; do
    if [[ "$(date +%s)" -ge "$deadline" ]]; then break; fi
    echo "$(date) Starting seed $seed"
    .venv/bin/python -u -m positive_lab.progression --width 64 --batch 24 --threads 3 --tag growing64 --seeds "$seed" --deadline "$deadline"
done
echo "$(date) End of queue"
