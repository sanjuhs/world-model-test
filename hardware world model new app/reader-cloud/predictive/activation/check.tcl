set pdk $::env(ASAP)
set corner $::env(CORNER)
foreach view [lsort [glob $pdk/$corner/*.lib]] {read_liberty $view}
read_db opt.odb
read_sdc block.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
source profile.tcl
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
check_setup -verbose
report_worst_slack -max -digits 5
report_worst_slack -min -digits 5
puts RULES
report_check_types -max_slew -max_capacitance -min_pulse_width -min_period -clock_gating_setup -clock_gating_hold -violators -digits 5
puts PATHS
report_checks -path_delay min_max -fields {slew capacitance} -digits 5
puts PORTS
report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -digits 5 -group_path_count 1000
puts INPUTS
report_checks -from [all_inputs -no_clocks] -path_delay min_max -fields {slew capacitance} -group_path_count 20000 -endpoint_path_count 16 -unique_paths_to_endpoint -digits 5
exit
