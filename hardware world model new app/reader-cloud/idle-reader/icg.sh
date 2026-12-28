#!/bin/sh
# Run in a post-hold-repair directory after drive/timing.sh
set -eu
sed '/^report_design_area/,$d' loaded.tcl > check.tcl
cat >> check.tcl <<'TCL'
set controls [get_pins -of_objects [get_cells -filter "ref_name == ICGX4H7R" *] -filter "name == E"]
puts "GATES [llength $controls]"
report_checks -to $controls -path_delay min_max -digits 6 -group_path_count 128
exit
TCL
for c in tt ss ff;do
    ENDPOINT=rx FF=100 LIB="$c.lib" "$OR_BIN" -threads 1 -no_init -exit check.tcl > "$c.icg" 2>&1
done
