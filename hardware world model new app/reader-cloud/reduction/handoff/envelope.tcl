read_liberty $::env(LIB)
read_db opt.odb
read_sdc bridge.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
foreach early {0.20} {
  foreach late {0.920 1.050} {
    foreach cap {0.005 0.050 0.100 0.200} {
        set_load $cap [all_outputs]
        set_input_delay -clock fast -min $early [get_ports rx*]
        set_input_delay -clock fast -max $late [get_ports rx*]
        set_input_transition -min 0.050 [get_ports rx*]
        set_input_transition -max 0.520 [get_ports rx*]
        puts "WINDOW $early $late $cap"
        report_worst_slack -max -digits 6
        report_worst_slack -min -digits 6
        report_check_types -max_slew -max_capacitance -violators
        puts WORST
        report_checks -path_delay min_max -fields {slew capacitance} -digits 6
    }
  }
}
exit
