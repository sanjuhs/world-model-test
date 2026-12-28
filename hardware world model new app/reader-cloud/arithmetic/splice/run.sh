#!/bin/sh
# A cached reference splice and fused engine can be supplied independently.
set -eu
: "${PDK:?Set absolute path to ICsprout55 cache}"
export OR_BIN=${OR_BIN:-openroad}
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
rd="$src/../../reduction"
root=$(mktemp -d "${TMPDIR:-/tmp}/treeswitch.XXXXXXXX")
echo "Scratch $root"
cd "$root"

one() (
    set -eu
    mkdir "$1"
    cd "$1"
    case "$1" in
        tx73) sh "$rd/phy/build.sh" tx 73 ;;
        b16) sh "$rd/phy/drive/build.sh" 16 102 ;;
        hf16-102-24)
            mkdir ../f16-102-24
            (cd ../f16-102-24; sh "$rd/phy/drive/build.sh" 16 102 24)
            sh "$rd/phy/drive/hold.sh" f16-102-24 ;;
        loaded16) sh "$rd/handoff/build.sh" loaded 16 ;;
        feeder) sh "$rd/../activation/storage/controller/group.sh" icg packed 16 ;;
        fold)
            sh "$rd/fold/synth.sh" gated
            sh "$rd/fold/layout.sh" 16 ;;
        packer) sh "$rd/packer/layout.sh" 16 tree ;;
        hop) sh "$rd/hop/layout.sh" 65 split ;;
        engine) sh "$src/../tree/build.sh" fused ;;
    esac
)
batch() {
    pids=""
    for block in "$@"; do
        one "$block" > "$block.log" 2>&1 &
        pids="$pids $!"
    done
    failed=0
    for pid in $pids; do wait "$pid" || failed=1; done
    if [ "$failed" = 1 ]; then echo "Inspect $root/*.log"; exit 1; fi
}
export PYTHONDONTWRITEBYTECODE=1
if [ -z "${BLOCKS:-}" ]; then
    mkdir blocks
    batch tx73 b16 hf16-102-24
    batch loaded16 feeder hop
    batch fold packer
    for f in tx73 b16 hf16-102-24; do ln -s "../$f/ss_opt.v" "blocks/$f.v"; done
    for f in loaded16 feeder packer hop; do ln -s "../$f/repaired/gates.v" "blocks/$f.v"; done
    ln -s ../fold/repaired/fix/gates.v blocks/fold.v
    BLOCKS="$root/blocks"
fi
if [ -z "${TREE_FINAL:-}" ]; then
    batch engine
    TREE_FINAL="$root/engine/repaired/fix/close/final"
fi
python3 -B "$src/joined.py" "$BLOCKS" "$TREE_FINAL/gates.v" --jobs "${JOBS:-4}"
python3 -B "$src/joined.py" "$BLOCKS" "$TREE_FINAL/wide/gates.v" --jobs "${JOBS:-4}" --wide
python3 -B "$src/test_joined.py"
