set pdk $::env(ASAP)
set top $::env(TOP)
set corner $::env(CORNER)
foreach view [lsort [glob $pdk/$corner/*.lib]] {read_liberty $view}
read_db opt.odb
read_sdc block.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
check_setup -verbose
set tests {300}
if {$top eq "packer"} {set tests {300 250 200 160}}
if {$top eq "bridge"} {set tests {250}}
foreach w $tests {
    if {$top eq "packer"} {set_input_transition -max $w [get_ports in_*]}
    puts "WINDOW $w"
    report_worst_slack -max -digits 5
    report_worst_slack -min -digits 5
    report_check_types -max_slew -max_capacitance -min_pulse_width -min_period -clock_gating_setup -clock_gating_hold -violators -digits 5
    puts PATHS
    report_checks -path_delay min_max -fields {slew capacitance} -digits 5
    puts OUTPUTS
    report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -group_path_count 1000 -digits 5
    puts INPUTS
    if {$top eq "fold"} {report_checks -from [get_ports in_fault] -path_delay min_max -fields {slew capacitance} -digits 5}
    report_checks -from [all_inputs -no_clocks] -path_delay min_max -fields {slew capacitance} -group_path_count 20000 -endpoint_path_count 16 -unique_paths_to_endpoint -digits 5
}
exit
