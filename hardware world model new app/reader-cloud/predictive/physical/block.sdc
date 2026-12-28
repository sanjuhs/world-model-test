# ASAP7 RVT library units are ps and fF. No paths are waived.
if {$::env(TOP) eq "bridge"} {
    create_clock -name fast -period 2000 [get_ports clk]
    create_clock -name slow -period 6000 -waveform {1000 4000} [get_ports slow_clk]
} else {
    create_clock -name word -period 6000 [get_ports clk]
}
set_clock_uncertainty -setup 50 [all_clocks]
set_clock_uncertainty -hold 20 [all_clocks]
set_clock_transition 50 [all_clocks]
set_input_transition 50 [all_inputs]
set_load 5 [all_outputs]
switch $::env(TOP) {
    stream {
        set_input_delay -clock word -min 100 [get_ports {rx* x x_valid rst_n}]
        set_input_delay -clock word -max 350 [get_ports {x_valid rst_n}]
        set_input_delay -clock word -max 1500 [get_ports rx*]
        set_input_delay -clock word -max 3900 [get_ports x]
        set_input_transition -min 10 [get_ports {x rx*}]
        set_input_transition -max 300 [get_ports {x rx*}]
        set_output_delay -clock word -min -100 [all_outputs]
        set_output_delay -clock word -max 4000 [all_outputs]
        set_output_delay -clock word -max 3400 [get_ports commit]
        set_output_delay -clock word -max 2450 [get_ports x_take]
    }
    bridge {
        set_input_delay -clock fast -min 200 [get_ports {rx* rst_n}]
        set_input_delay -clock fast -max 1050 [get_ports {rx* rst_n}]
        set_input_transition -min 25 [get_ports rx*]
        set_input_transition -max 250 [get_ports rx*]
        set_output_delay -clock slow -min -100 [all_outputs]
        set_output_delay -clock slow -max 4500 [all_outputs]
        set_load 100 [all_outputs]
        set_load 200 [get_ports abort]
    }
    packer {
        set_input_delay -clock word -min 200 [get_ports {rst_n start wait_slots* in_*}]
        set_input_delay -clock word -max 1500 [get_ports {rst_n start wait_slots* in_*}]
        set_input_delay -clock word -max 2500 [get_ports in_*]
        set_input_transition -min 10 [get_ports in_*]
        set_input_transition -max 300 [get_ports in_*]
        set_output_delay -clock word -min -200 [all_outputs]
        set_output_delay -clock word -max 3500 [all_outputs]
        set_load 100 [all_outputs]
    }
    fold {
        set_input_delay -clock word -min 100 [get_ports {rst_n in*}]
        set_input_delay -clock word -max 2000 [get_ports {rst_n in*}]
        set_input_delay -clock word -max 2600 [get_ports in_commit]
        set_input_transition -min 5 [get_ports in*]
        set_input_transition -max 300 [get_ports in*]
        set_output_delay -clock word -min -100 [all_outputs]
        set_output_delay -clock word -max 2000 [all_outputs]
        set_output_delay -clock word -min -200 [get_ports out_valid]
        set_output_delay -clock word -max 3500 [get_ports out_valid]
        set_load 100 [get_ports out_valid]
        for {set i 0} {$i<60} {incr i} {
            set pin [get_ports [format {out_value[%d]} $i]]
            set_output_delay -clock word -min -200 $pin
            set_output_delay -clock word -max 3500 $pin
            set_load 100 $pin
        }
    }
}
