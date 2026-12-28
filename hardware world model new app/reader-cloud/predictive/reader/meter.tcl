set pdk $::env(ASAP)
set top $::env(TOP)
set corner $::env(CORNER)
set load $::env(LOAD)
foreach file [lsort [glob $pdk/$corner/*.lib]] {read_liberty $file}
read_db opt.odb
read_sdc block.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
if {$top eq "tx"} {
    set bus [get_ports tx_data*]
    set scope tb/sender
    set inputbus [get_ports in_data*]
} else {
    set bus [get_ports {rx_data* rx_valid rx_start rx_error}]
    set scope tb/receiver
    set inputbus [get_ports wire_data*]
}
set_load $load $bus
estimate_parasitics -global_routing
report_design_area
report_parasitic_annotation -report_unannotated
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts RULES
report_check_types -max_slew -max_capacitance -min_pulse_width -min_period -clock_gating_setup -clock_gating_hold -violators -digits 5
puts PORTS
report_checks -to $bus -path_delay min_max -fields {slew capacitance} -digits 6 -group_path_count 200
puts GATES
set enables [get_pins -quiet *_leaf*/ENA]
puts "COUNT [llength $enables]"
if {[llength $enables]} {
    report_checks -to $enables -path_delay min_max -digits 6 -group_path_count 64 -format end
}
puts INPUTS
if {($top eq "tx" && $load==2) || ($top eq "rx" && $load==30)} {
    foreach pin $inputbus {
        report_checks -from $pin -path_delay min_max -fields {slew capacitance} -digits 6
    }
}
puts CRITICAL
report_checks -path_delay min_max -fields {slew capacitance} -digits 6
if {$corner eq "TT" && [info exists ::env(REPLAY)]} {
    delete_clock [all_clocks]
    create_clock -name virtual -period 2000
    set_input_delay -clock virtual 0 [get_ports clk]
    set_input_transition 50 [get_ports clk]
    foreach tag {quiet_138 quiet_196 random_138 quantized_138 random_196 quantized_196} {
        puts "ACTIVITY $tag"
        read_vcd -scope $scope $::env(REPLAY)/$tag.vcd
        report_activity_annotation
        report_power -digits 9
    }
}
exit
