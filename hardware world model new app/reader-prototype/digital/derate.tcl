# A second STA pass on the same routed logic at 500 MHz SDR.
# Read a 2 ns SDC with 1 ns center offset and the same 100 ps uncertainty band.
read_liberty $::env(LIB)
read_db opt.odb
read_sdc half.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_tns -max -digits 6
report_tns -min -digits 6
report_checks -path_delay min_max -sort_by_slack -group_path_count 1 -digits 5
report_check_types -max_slew -max_capacitance -violators -digits 5
exit
