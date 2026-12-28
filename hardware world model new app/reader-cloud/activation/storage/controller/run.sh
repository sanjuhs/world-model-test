#!/bin/sh
# Build outside Git. Two concurrent configurations, up to three STA workers each.
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
PDK=${READER_PDK:-/tmp/reader-ics55-v1-cache}
PDK=$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$PDK")
OR_BIN=${OR_BIN:-openroad}
export PDK OR_BIN PYTHONDONTWRITEBYTECODE=1
unset HOLD
python3 -B "$here/../../../../reader-prototype/digital/fetch_pdk.py" "$PDK"
work=$(mktemp -d /tmp/activation-controller.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
one() (
    set -e
    name=$1
    mkdir "$work/$name"
    cd "$work/$name"
    case "$name" in
        shift2|ring)
            if [ "$name" = ring ]; then design="$here/ring.v"; else design="$here/../pack.v"; fi
            sh "$here/build.sh" "$design"
            sh "$here/repair.sh"
            cd repaired
            sh "$here/meter.sh"
            sh "$here/measure.sh" ;;
        *)
            case "$name" in
                flat) sh "$here/group.sh" flat packed ;;
                icg) sh "$here/group.sh" icg packed ;;
                raw) sh "$here/group.sh" icg unpacked ;;
                split8) sh "$here/group.sh" icg packed 8 ;;
                split16) sh "$here/group.sh" icg packed 16 ;;
                raw8) sh "$here/group.sh" icg unpacked 8 ;;
                *) exit 2 ;;
            esac
            cd repaired
            case "$name" in
                raw*) sh "$here/joined.sh" raw ;;
                *) sh "$here/joined.sh" packed ;;
            esac
            sh "$here/joint.sh"
            sh "$here/corner.sh" ;;
    esac
    echo "Built $name"
)
pair() {
    one "$1" & a=$!
    one "$2" & b=$!
    failed=0
    wait "$a" || failed=1
    wait "$b" || failed=1
    if [ "$failed" != 0 ]; then exit 1; fi
}
pair shift2 ring
pair flat icg
pair raw split8
pair split16 raw8
python3 -B "$here/extract.py" "$work"
python3 -B "$here/edges.py" "$work"
python3 -B "$here/budget.py"
sh "$here/verify.sh"
