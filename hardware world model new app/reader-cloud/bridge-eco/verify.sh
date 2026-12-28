#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/checkbridge.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
python3 -B "$src/../stream/stripe.py"
iverilog -g2012 -DPIPELINE -s three -o three "$src/../stream/three.sv" "$src/bridge.v" "$src/../stream/stream.v" "$src/../digital/reader.v"
sh "$src/check.sh"
