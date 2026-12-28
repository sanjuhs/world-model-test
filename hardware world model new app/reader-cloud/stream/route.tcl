set pdk $::env(PDK)
read_lef $pdk/N551P6M_ecos.lef
read_lef $pdk/ics55_LLSC_H7CR_ecos.lef
read_liberty tt.lib
read_verilog synth.v
link_design stream
read_sdc stream.sdc
initialize_floorplan -die_area {0 0 300 300} -core_area {4 4.2 296 296.8} -site core7
make_tracks
set_routing_layers -signal MET2-MET5 -clock MET2-MET5
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
place_pins -hor_layers MET5 -ver_layers MET4
global_placement -density 0.49
estimate_parasitics -placement
if {[file exists pipeline.ys]} {
    repair_design -slew_margin 55 -cap_margin 35
} else {
    repair_design
}
detailed_placement
check_placement -verbose
clock_tree_synthesis -no_insertion_delay -buf_list {BUFX4H7R BUFX8H7R BUFX12H7R} -root_buf BUFX8H7R -sink_clustering_enable -sink_clustering_size 16 -sink_clustering_max_diameter 35
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
repair_timing -setup -setup_margin 0.03 -max_iterations 40
repair_timing -hold -allow_setup_violations -hold_margin 0.035 -max_buffer_percent 55 -max_iterations 25
detailed_placement
check_placement -verbose
global_route -congestion_iterations 35
estimate_parasitics -global_routing
global_route -start_incremental
if {[file exists pipeline.ys]} {
    repair_design -slew_margin 48 -cap_margin 30
}
repair_timing -setup -setup_margin 0.02 -max_iterations 50
repair_timing -hold -allow_setup_violations -hold_margin 0.02 -max_buffer_percent 55 -max_iterations 20
detailed_placement
check_placement -verbose
global_route -end_incremental
estimate_parasitics -global_routing
report_design_area
report_worst_slack -max
report_worst_slack -min
write_db opt.odb
write_verilog gates.v
exit
