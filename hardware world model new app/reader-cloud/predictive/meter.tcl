set top $::env(TOP)
set corner $::env(CORNER)
set load $::env(LOAD)
set pdk $::env(ASAP)
foreach f [lsort [glob $pdk/$corner/*.lib]] {read_liberty $f}
read_db $::env(DESIGN)/opt.odb
read_sdc $::env(DESIGN)/block.sdc
source $pdk/setRC.tcl
set_propagated_clock [all_clocks]
if {[info exists ::env(SHORT)] && $::env(SHORT) eq "1"} {
    # The repaired short-profile SDC already has its own loads.
} elseif {$top eq "fold"} {
    set_load $load [get_ports out_valid]
    for {set i 0} {$i<60} {incr i} {
        set_load $load [get_ports [format {out_value[%d]} $i]]
    }
} else {
    set_load $load [all_outputs]
    if {$top eq "bridge"} {set_load [expr {2*$load}] [get_ports abort]}
}
if {$top eq "packer"} {set_input_transition -max 250 [get_ports in_*]}
estimate_parasitics -global_routing
report_units
report_design_area
report_parasitic_annotation
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
puts RULES
report_check_types -max_slew -max_capacitance -min_pulse_width -min_period -clock_gating_setup -clock_gating_hold -violators -digits 5
set scope tb/dut
set modes {quiet random quantized}
if {$top eq "bridge"} {
    set modes {quiet random quantized random_138 quantized_138}
    set scope pace/dut
}
if {$top eq "packer"} {set modes {quiet random}}
foreach method {default vcd_clock} {
    if {$method eq "vcd_clock"} {
        delete_clock [all_clocks]
        create_clock -name virtual -period [expr {$top eq "bridge" ? 2000 : 6000}]
        set wires [get_ports clk]
        if {$top eq "bridge"} {set wires [get_ports {clk slow_clk}]}
        set_input_delay -clock virtual 0 $wires
        set_input_transition 50 $wires
    }
    puts "METHOD $method"
    foreach mode $modes {
        puts "ACTIVITY $mode"
        read_vcd -scope $scope $::env(REPLAY)/$mode.vcd
        report_activity_annotation
        report_power -digits 9
    }
}
exit
