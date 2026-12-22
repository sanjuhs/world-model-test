#!/bin/bash
# Local exploratory runs. Keep the primary comparison and its logs unchanged.
set -e
cd "$(dirname "$0")/.."
for spec in '24 2' '96 2' '48 1' '48 4' '48 2 aux'; do
  read -r width depth option <<< "$spec"
  tag="width${width}_depth${depth}${option:-}"
  extra=()
  if [[ "$option" = aux ]]; then extra+=(--aux); fi
  for seed in 17 29 41; do
    for kind in signed A B C; do
      base="positive_lab/runs/$tag/${kind}_${seed}"
      if [[ -s "$base.pt" && -s "$base.json" ]]; then continue; fi
      mkdir -p "positive_lab/runs/$tag"
      .venv/bin/python -m positive_lab.run --width "$width" --depth "$depth" --seeds "$seed" --kinds "$kind" --steps 600 --test --tag "$tag" "${extra[@]}" >> "positive_lab/runs/$tag.log" 2>&1
      echo "$(date '+%H:%M:%S') $tag $seed $kind finished"
    done
  done
done
