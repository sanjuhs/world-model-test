set pdk $::env(ASAP)
set top $::env(TOP)
read_lef $pdk/lef/asap7_tech_1x_201209.lef
read_lef $pdk/lef/asap7sc7p5t_28_R_1x_220121a.lef
foreach view [lsort [glob $pdk/TT/*.lib]] {read_liberty $view}
read_verilog $::env(NETLIST)
link_design $top
read_sdc block.sdc
report_units
set size [dict get {stream 63 fold 43 packer 77 bridge 46} $top]
set upper [expr {$size-1.1}]
initialize_floorplan -die_area [list 0 0 $size $size] -core_area [list 1.08 1.08 $upper $upper] -site asap7sc7p5t
source $pdk/openRoad/make_tracks.tcl
set_routing_layers -signal M2-M7 -clock M4-M7
set_global_routing_layer_adjustment M2-M7 0.25
source $pdk/setRC.tcl
if {$top eq "bridge" || $top eq "fold"} {
    buffer_ports -outputs -buffer_cell BUFx16f_ASAP7_75t_R
}
repair_tie_fanout TIELOx1_ASAP7_75t_R/L
repair_tie_fanout TIEHIx1_ASAP7_75t_R/H
place_pins -hor_layers M4 -ver_layers M5
global_placement -density 0.50
estimate_parasitics -placement
repair_design -slew_margin 35 -cap_margin 20
detailed_placement
check_placement -verbose
clock_tree_synthesis -no_insertion_delay -buf_list {BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R BUFx12_ASAP7_75t_R} -root_buf BUFx8_ASAP7_75t_R -sink_clustering_enable -sink_clustering_size 16 -sink_clustering_max_diameter 10
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
repair_timing -setup -setup_margin 50 -max_iterations 50
repair_timing -hold -allow_setup_violations -hold_margin 45 -max_buffer_percent 65 -max_iterations 30
detailed_placement
check_placement -verbose
global_route -congestion_iterations 45
estimate_parasitics -global_routing
report_design_area
report_worst_slack -max -digits 5
report_worst_slack -min -digits 5
write_db tt.odb
exit
