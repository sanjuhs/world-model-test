create_clock -name core -period 2.000 [get_ports clk]
set_clock_uncertainty -setup 0.050 [all_clocks]
set_clock_uncertainty -hold 0.020 [all_clocks]
set_input_transition 0.05 [all_inputs]
set_clock_transition 0.05 [all_clocks]
set_input_delay -clock core -min 0.30 [get_ports rst_n]
set_input_delay -clock core -max 0.40 [get_ports rst_n]
if {$::env(ENDPOINT) eq "tx"} {
    set_input_delay -clock core -min 0.30 [get_ports {in_valid in_data*}]
    set_input_delay -clock core -max 0.40 [get_ports {in_valid in_data*}]
    set_output_delay -clock core -max 0.25 [get_ports in_ready]
    set_output_delay -clock core -max 1.00 [get_ports tx_data*]
    set_output_delay -clock core -min 0.00 [all_outputs]
    set_load 0.002 [get_ports tx_data*]
    set_load 0.005 [get_ports in_ready]
} else {
    for {set i 0} {$i < 128} {incr i} {
        set p [get_ports [format {wire_data[%d]} $i]]
        set_input_delay -clock core -min [expr {0.30+0.5*($i%4)}] $p
        set_input_delay -clock core -max [expr {0.40+0.5*($i%4)}] $p
    }
    set_output_delay -clock core -max 0.25 [all_outputs]
    set_output_delay -clock core -min 0.00 [all_outputs]
    set_load 0.005 [all_outputs]
}
