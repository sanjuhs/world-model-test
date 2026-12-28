read_liberty $::env(LIB)
read_db ss_opt.odb
read_sdc reader.sdc
set_wire_rc -clock -layer MET4
set_wire_rc -signal -layer MET3
estimate_parasitics -global_routing
set_propagated_clock [all_clocks]
report_design_area
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
if {$::env(ENDPOINT) eq "tx"} {set scope tb/sender} else {set scope tb/receiver}
delete_clock [all_clocks]
create_clock -name virtual -period 2.0
set_input_delay -clock virtual 0 [get_ports clk]
set_input_transition .050 [get_ports clk]
foreach tag {quiet_138 random_138 quantized_138 random_196 quantized_196 mixed_138 escapes_138 maskwalk_138 mixed_196 escapes_196 maskwalk_196} {
    puts "ACTIVITY $tag"
    read_vcd -scope $scope ../$::env(RUN)/$tag.vcd
    report_activity_annotation
    report_power -digits 9
}
exit
