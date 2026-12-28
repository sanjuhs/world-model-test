read_liberty $::env(LIB)
read_db opt.odb
read_sdc packer.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
set_load .100 [all_outputs]
set_output_delay -clock slot -max 3.50 [all_outputs]
estimate_parasitics -global_routing
foreach slew {.471 .50 .60} {
    set_input_transition -max $slew [get_ports in_*]
    foreach late {1.5 2.0 2.5 3.0} {
        set_input_delay -clock slot -max $late [get_ports in_*]
        puts "POINT $late $slew"
        report_worst_slack -max -digits 6
        report_worst_slack -min -digits 6
        report_checks -from [get_ports in_*] -path_delay min_max -fields {slew capacitance} -digits 6
    }
}
exit
