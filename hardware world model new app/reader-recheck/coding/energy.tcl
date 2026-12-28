read_lef $::env(PDK)/N551P6M_ecos.lef
read_lef $::env(PDK)/ics55_LLSC_H7CR_ecos.lef
read_liberty tt.lib
read_verilog gates.v
link_design unpack
create_clock -name word -period 8.0 [get_ports clk]
set_input_transition 0.050 [all_inputs]
set_clock_transition 0.050 [all_clocks]
set_input_delay -clock word -max 0.5 [get_ports {coded* flags* start_pair}]
set_input_delay -clock word -min 0.1 [get_ports {coded* flags* start_pair}]
set_output_delay -clock word -max 0.5 [all_outputs]
set_output_delay -clock word -min 0 [all_outputs]
set_load 0.005 [all_outputs]
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_check_types -max_slew -max_capacitance -violators
set tags {random quantized}
if {$::env(KIND) eq "00"} {lappend tags random_plane quantized_plane}
foreach tag $tags {
    puts "ACTIVITY $tag"
    read_vcd -scope tb/dut $::env(KIND)_$tag.vcd
    report_activity_annotation
    report_power -digits 9
}
exit
