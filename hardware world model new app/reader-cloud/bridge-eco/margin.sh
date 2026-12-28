#!/bin/sh
# Run from the final routed design directory.
set -eu
sed '/^report_checks/,$d' power.tcl | sed 's/^read_sdc bridge.sdc/read_sdc probe.sdc/' > probe.tcl
printf '%s\n' 'report_checks -path_delay min_max -sort_by_slack -group_path_count 1 -digits 6' 'exit' >> probe.tcl
set -- "$PDK"/liberty/*_ss_*lib
for phase in 500 650 800 900 950 1000 1050 1100 1200 1400 1600 1800; do
    python3 -c 'from pathlib import Path
import sys
p=int(sys.argv[1])/1000
Path("probe.sdc").write_text(Path("bridge.sdc").read_text().replace("1.0 4.0",f"{p} {3+p}"))' "$phase"
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit probe.tcl > "phase-$phase.probe" 2>&1
done
for ps in 30 60; do
    python3 -c 'from pathlib import Path
import sys
p=int(sys.argv[1])/1000
Path("probe.sdc").write_text(Path("bridge.sdc").read_text().replace("max 0.85",f"max {0.85+p}").replace("min 0.20",f"min {0.20-p}"))' "$ps"
    LIB="$1" "$OR_BIN" -threads 1 -no_init -exit probe.tcl > "pressure-$ps.probe" 2>&1
done
