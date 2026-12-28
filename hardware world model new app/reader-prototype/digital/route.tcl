set pdk $::env(PDK)
read_lef $pdk/N551P6M_ecos.lef
read_lef $pdk/ics55_LLSC_H7CR_ecos.lef
read_liberty tt.lib
read_verilog synth.v
link_design reader
read_sdc reader.sdc
report_units
initialize_floorplan -die_area {0 0 92 92} -core_area {4 4.2 88 88.2} -site core7
# Buffer the forwarded output so the launch inverter sees a cell sink.
# This also avoids a null sink in this TritonCTS revision.
insert_buffer -buffer_cell BUFX2H7R -net tx_clk -buffer_name forwarded_drive
make_tracks
set_routing_layers -signal MET2-MET5 -clock MET2-MET5
set_wire_rc -signal -layer MET3
set_wire_rc -clock -layer MET4
report_layer_rc
place_pins -hor_layers MET5 -ver_layers MET4
global_placement -density 0.48
estimate_parasitics -placement
repair_design
detailed_placement
check_placement -verbose
clock_tree_synthesis -buf_list {BUFX4H7R BUFX8H7R BUFX12H7R} -root_buf BUFX8H7R -sink_clustering_enable -sink_clustering_size 16 -sink_clustering_max_diameter 35
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
repair_timing -setup -hold -hold_margin 0.03 -setup_margin 0.06 -max_buffer_percent 40
detailed_placement
check_placement -verbose
global_route -congestion_iterations 40
estimate_parasitics -global_routing
report_worst_slack -max
report_worst_slack -min
report_design_area
write_db grt.odb
exit
