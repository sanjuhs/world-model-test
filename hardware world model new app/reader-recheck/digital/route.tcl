set pdk $::env(READER_PDK)
read_lef $pdk/N551P6M_ecos.lef
read_lef cells.lef
read_liberty tt.lib
read_verilog synth.v
link_design reader
read_sdc reader.sdc
set side $::env(SIDE)
initialize_floorplan -die_area "0 0 $side $side" -core_area "4 4.2 [expr {$side-4}] [expr {$side-4}]" -site core7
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
set clocks {tx_fast tx_word rx_fast}
if {$::env(ICG)} {
    foreach pin [get_pins */ECK] {lappend clocks [get_full_name $pin]}
}
if {[llength $clocks] != (3+5*$::env(ICG))} {error "Missing clock gates"}
clock_tree_synthesis -clk_nets $clocks -no_insertion_delay -buf_list {BUFX4H7R BUFX8H7R BUFX12H7R} -root_buf BUFX8H7R -sink_clustering_enable -sink_clustering_size 16 -sink_clustering_max_diameter 35
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
repair_timing -setup -setup_margin 0.05 -max_iterations 20
repair_timing -hold -allow_setup_violations -hold_margin 0.03 -max_buffer_percent 70 -max_iterations 20
detailed_placement
check_placement -verbose
global_route -congestion_iterations 30
estimate_parasitics -global_routing
foreach margin {0.06 0.02} {
    global_route -start_incremental
    repair_timing -setup -setup_margin $margin -max_iterations 40
    repair_timing -hold -allow_setup_violations -hold_margin 0.018 -max_buffer_percent 70 -max_iterations 12
    detailed_placement
    check_placement -verbose
    global_route -end_incremental
    estimate_parasitics -global_routing
}
report_design_area
report_worst_slack -max
report_worst_slack -min
write_db opt.odb
write_verilog gates.v
exit
