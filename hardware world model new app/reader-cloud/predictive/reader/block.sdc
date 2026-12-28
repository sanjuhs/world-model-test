# ASAP7 uses ps and fF. Match the fixed framing and 4-phase serializer.
create_clock -name core -period 2000 [get_ports clk]
set_clock_uncertainty -setup 50 [all_clocks]
set_clock_uncertainty -hold 20 [all_clocks]
set_clock_transition 50 [all_clocks]
set_input_transition 50 [all_inputs]
set_input_delay -clock core -min 300 [get_ports rst_n]
set_input_delay -clock core -max 400 [get_ports rst_n]
set_load 5 [all_outputs]
set_output_delay -clock core -max 250 [all_outputs]
set_output_delay -clock core -min 0 [all_outputs]
if {$::env(TOP) eq "tx"} {
    set_input_delay -clock core -min 300 [get_ports {in_valid in_data* in_mask*}]
    set_input_delay -clock core -max 400 [get_ports {in_valid in_data* in_mask*}]
    set_output_delay -clock core -max 1000 [get_ports tx_data*]
    set_load 2 [get_ports tx_data*]
} else {
    set_input_transition -min 5 [get_ports wire_data*]
    set_input_transition -max 50 [get_ports wire_data*]
    for {set i 0} {$i<128} {incr i} {
        set pin [get_ports [format {wire_data[%d]} $i]]
        set_input_delay -clock core -min [expr {270+500*($i%4)}] $pin
        set_input_delay -clock core -max [expr {430+500*($i%4)}] $pin
    }
    set bus [get_ports {rx_data* rx_valid rx_start rx_error}]
    set_output_delay -clock core -min -200 $bus
    set_output_delay -clock core -max 900 $bus
    set_load 30 $bus
}
