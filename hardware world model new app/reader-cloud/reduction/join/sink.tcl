read_liberty $::env(LIB)
read_db $::env(PACKER)/opt.odb
read_sdc packer.sdc
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
set_propagated_clock [all_clocks]
set_load .100 [all_outputs]
set_output_delay -clock slot -max 3.50 [all_outputs]
estimate_parasitics -global_routing
set_input_transition -max .600 [get_ports in_*]
set_input_delay -clock slot -max 2.50 [get_ports in_*]
foreach slew {.010 .025 .050} {
    set_input_transition -min $slew [get_ports in_*]
    puts "SLEW $slew"
    report_worst_slack -max -digits 6
    report_worst_slack -min -digits 6
    report_checks -from [get_ports in_*] -path_delay min_max -fields {slew capacitance} -digits 6
}
exit
