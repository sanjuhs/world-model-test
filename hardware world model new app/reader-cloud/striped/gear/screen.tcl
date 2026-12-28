read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_load [expr {$::env(FF)/1000.}] [all_outputs]
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_design_area
report_parasitic_annotation -report_unannotated
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts RULES
report_check_types -max_slew -max_capacitance -min_period -min_pulse_width -clock_gating_setup -clock_gating_hold -violators
puts PORTS
report_checks -to [all_outputs] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 10
puts INPUTS
report_checks -from [get_ports in_data*] -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 2048 -endpoint_path_count 128 -unique_paths_to_endpoint
puts ICGE
set controls [get_pins -of_objects [get_cells -filter "ref_name == ICGX4H7R" *] -filter "name == E"]
puts "GATES [llength $controls]"
report_checks -to $controls -path_delay min_max -digits 6 -group_path_count 16
puts PATHS
report_checks -path_delay min_max -digits 6
if {$::env(FF) == 5} {
    # Matched gate VCD. Remove the ideal propagated clock after timing.
    delete_clock [all_clocks]
    create_clock -name virtual -period 2.000
    set_input_delay -clock virtual 0 [get_ports clk]
    set_input_transition 0.050 [get_ports clk]
    foreach key {quiet_138 random_138 quantized_138 random_163 quantized_163 random_196 quantized_196} {
        puts "ACTIVITY $key"
        read_vcd -scope tb/dut $key.vcd
        report_activity_annotation
        report_power -digits 9
    }
} else {
    foreach late {0.43 0.60 0.80} {
        set_input_transition -min 0.005 [get_ports in_data*]
        set_input_transition -max 0.150 [get_ports in_data*]
        set_input_delay -clock core -min 0.200 [get_ports in_data*]
        set_input_delay -clock core -max $late [get_ports in_data*]
        puts "GUARD $late"
        report_worst_slack -max -digits 6
        report_worst_slack -min -digits 6
    }
}
exit
