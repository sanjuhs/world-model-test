#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
d=$(mktemp -d "${TMPDIR:-/tmp}/trailer-rtl.XXXXXX")
trap 'rm -f "$d/rtl" "$d/frame.v" "$d/tb.sv" "$d"/*.raw; rmdir "$d"' EXIT
sh "$root/test.sh" "$d" rtl
