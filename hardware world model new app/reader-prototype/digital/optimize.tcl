read_liberty tt.lib
read_db grt.odb
read_sdc reader.sdc
set_propagated_clock [all_clocks]
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
estimate_parasitics -global_routing
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
global_route -start_incremental
repair_timing -setup -setup_margin 0.075 -max_iterations 20
detailed_placement
check_placement -verbose
global_route -end_incremental
estimate_parasitics -global_routing -spef_file global.spef
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
report_design_area
write_db opt.odb
write_verilog gates.v
detailed_route -output_drc drc.rpt -output_guide_coverage coverage.csv -droute_end_iter 30 -verbose 1
puts "ROUTED [design_is_routed -verbose]"
report_wire_length -detailed_route -summary
write_db routed.odb
write_def routed.def
write_verilog routed.v
exit
