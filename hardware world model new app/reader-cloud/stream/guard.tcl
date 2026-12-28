read_liberty $::env(LIB)
read_db opt.odb
read_sdc stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
set_clock_uncertainty -setup 0.050 [all_clocks]
set_clock_uncertainty -hold 0.020 [all_clocks]
set_input_delay -clock word -max 1.5 [get_ports rx*]
set_input_delay -clock word -min 0.10 [get_ports rx*]
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_checks -from [get_ports rx*] -path_delay min_max -sort_by_slack -digits 6
report_check_types -max_slew -max_capacitance -violators
exit
