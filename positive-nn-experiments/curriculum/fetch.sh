#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
dst=corpus_v1/source
mkdir -p "$dst"
repo=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
fetch() {
    path="$dst/$1.txt"
    size="$2"
    if [ -f "$path" ] && [ "$(wc -c <"$path")" -eq "$size" ]; then return; fi
    curl --fail --silent --show-error --location --retry 3 --range "0-$((size-1))" --max-filesize "$size" \
        "$repo/TinyStoriesV2-GPT4-$1.txt" -o "$path.part"
    test "$(wc -c <"$path.part")" -eq "$size"
    mv "$path.part" "$path"
}
fetch train 64000000
fetch valid 8000000
