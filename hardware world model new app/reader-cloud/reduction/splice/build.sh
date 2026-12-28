#!/bin/sh
# Rebuild only the nine block variants needed for the two complete paths.
# Every child flow runs in a fresh directory outside the source tree.
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
rd=$(CDPATH='' cd "$src/.." && pwd)
clk="$rd/../stream/clocked"
export PDK="${PDK:?Set PDK to an external ICsprout55 cache}"
export OR_BIN="${OR_BIN:-openroad}"
export PYTHONDONTWRITEBYTECODE=1
root=$(mktemp -d "${TMPDIR:-/tmp}/splicebuild.XXXXXXXX")
echo "Scratch $root"
cd "$root"
mkdir -p blocks tx73 b16 f16-102-24 hf16-102-24 loaded16 feeder engine fold packer hop
one() (
    set -eu
    cd "$1"
    case "$1" in
        tx73) sh "$rd/phy/build.sh" tx 73 ;;
        b16) sh "$rd/phy/drive/build.sh" 16 102 ;;
        hf16-102-24)
            (cd ../f16-102-24 && sh "$rd/phy/drive/build.sh" 16 102 24)
            sh "$rd/phy/drive/hold.sh" f16-102-24 ;;
        loaded16) sh "$rd/handoff/build.sh" loaded 16 ;;
        feeder) sh "$rd/../activation/storage/controller/group.sh" icg packed 16 ;;
        engine)
            sh "$clk/synth.sh" deep
            sh "$clk/route.sh" 16
            cd repaired
            sh "$clk/hold.sh"
            cd fix
            sh "$clk/tap.sh" ;;
        fold)
            sh "$rd/fold/synth.sh" gated
            sh "$rd/fold/layout.sh" 16 ;;
        packer) sh "$rd/packer/layout.sh" 16 tree ;;
        hop) sh "$rd/hop/layout.sh" 65 split ;;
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
    if [ "$failed" = 1 ]; then echo "Inspect $root/*.log";exit 1; fi
    echo "Built $*"
}
batch tx73 b16 hf16-102-24
batch loaded16 feeder hop
batch fold packer engine
for f in tx73 b16 hf16-102-24; do ln -s "../$f/ss_opt.v" "blocks/$f.v"; done
for f in loaded16 feeder packer hop; do ln -s "../$f/repaired/gates.v" "blocks/$f.v"; done
ln -s ../engine/repaired/fix/output/gates.v blocks/engine.v
ln -s ../fold/repaired/fix/gates.v blocks/fold.v
echo "Run python3 -B \"$src/replay.py\" \"$root/blocks\""
