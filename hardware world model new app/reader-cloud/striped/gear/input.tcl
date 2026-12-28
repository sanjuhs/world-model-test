# Run each data contract independently on one 5 fF database.
read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
set pins [get_ports in_data*]
set n $::env(N)
if {$n>1} {
    set_multicycle_path -setup $n -from $pins
    set_multicycle_path -hold [expr {$n-1}] -from $pins
}
foreach slope {0.150 0.300 0.400} {
foreach early {0.200 0.300} {
    set_input_delay -clock core -min $early $pins
    set_input_transition -min 0.005 $pins
    set_input_transition -max $slope $pins
    if {$n==1} {set late 0.8} else {set late 25.0}
    set_input_delay -clock core -max $late $pins
    puts "WINDOW $n $early $late $slope"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_check_types -max_slew -max_capacitance -min_period -min_pulse_width -clock_gating_setup -clock_gating_hold -violators -digits 6
    puts DATA
    report_checks -from $pins -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 2048 -endpoint_path_count 128 -unique_paths_to_endpoint
}
}
exit
