# Reuse the retimed engine. Only the input window on x changes.
read_liberty $::env(LIB)
read_db $::env(THIRD)/opt.odb
read_sdc $::env(THIRD)/stream.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
foreach slew {0.025 0.050 0.100 0.200 0.300} {
  set_input_transition $slew [get_ports x]
  foreach late {3.0 3.9} {
    set_input_delay -clock word -max $late [get_ports x]
    set_input_delay -clock word -min 0.1 [get_ports x]
    puts "WINDOW $slew $late"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    puts "TAKE"
    report_checks -to [get_ports x_take] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 1
    puts "PIN_LIMITS"
    report_check_types -max_slew -max_capacitance -violators

    puts "DATA"
    report_checks -from [get_ports x] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 100 -endpoint_path_count 1
  }
}
exit
