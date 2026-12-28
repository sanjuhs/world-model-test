set pdk $::env(READER_PDK)
read_lef $pdk/N551P6M_ecos.lef
read_lef cells.lef
read_liberty tt.lib
read_verilog synth.v
link_design reader
read_sdc reader.sdc
initialize_floorplan -die_area "0 0 $::env(SIDE) $::env(SIDE)" -core_area "4 4.2 [expr {$::env(SIDE)-4}] [expr {$::env(SIDE)-4}]" -site core7
insert_buffer -buffer_cell BUFX2H7R -net tx_clk -buffer_name forwarded_drive
make_tracks
set_routing_layers -signal MET2-MET5 -clock MET2-MET5
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
place_pins -hor_layers MET5 -ver_layers MET4
global_placement -density 0.50
estimate_parasitics -placement
repair_design
detailed_placement
check_placement -verbose
# This CTS version treats clock gates as sinks. Name all nine generated trees.
set clocks {clk rx_clk}
foreach pin [get_pins */ECK] {
    lappend clocks [get_full_name $pin]
}
if {[llength $clocks] != 11} {error "Missing clock gates"}
clock_tree_synthesis -clk_nets $clocks -no_insertion_delay -buf_list {BUFX4H7R BUFX8H7R BUFX12H7R} -root_buf BUFX8H7R -sink_clustering_enable -sink_clustering_size 16 -sink_clustering_max_diameter 35
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
repair_timing -setup -setup_margin 0.05 -max_iterations 20
# For the largest tree, defer hold insertion until after global routing.
if {$::env(SIDE) < 183} {
    repair_timing -hold -hold_margin 0.02 -max_buffer_percent 70 -max_iterations 20
}
detailed_placement
check_placement -verbose
global_route -congestion_iterations 30
estimate_parasitics -global_routing
global_route -start_incremental
repair_timing -setup -setup_margin 0.05 -max_iterations 15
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
