read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_design_area
report_parasitic_annotation -report_unannotated
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts RULES
report_check_types -max_slew -max_capacitance -min_period -min_pulse_width -violators
puts PORTS
report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 200
puts CRITICAL
report_checks -path_delay min_max -fields {slew capacitance} -digits 6
if {$::env(ENDPOINT) eq "rx"} {
    foreach late {0.335 0.400 0.430} {
        foreach slew {0.005 0.019 0.034 0.050} {
            set_input_transition $slew [get_ports wire_data*]
            for {set i 0} {$i<128} {incr i} {
                set pin [get_ports [format {wire_data[%d]} $i]]
                set_input_delay -clock core -min [expr {0.270+0.5*($i%4)}] $pin
                set_input_delay -clock core -max [expr {$late+0.5*($i%4)}] $pin
            }
            puts "GUARD $late $slew"
            report_worst_slack -max -digits 6
            report_worst_slack -min -digits 6
            report_checks -from [get_ports wire_data*] -path_delay min_max -fields {slew capacitance} -digits 6
        }
    }
}
exit
