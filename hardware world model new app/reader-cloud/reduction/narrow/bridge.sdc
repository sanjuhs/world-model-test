# Same upstream constraints as fold/window.sh.
set_input_delay -clock word -max 2.60 [get_ports in_commit]
set_input_transition -max 0.45 [get_ports {in_commit in_value* in_valid}]
set_input_transition -max 0.25 [get_ports in_exp*]
set_input_transition -max 0.60 [get_ports in_fault]
# Only 36 data bits and valid connect to the packer. Leave aliases at 5 fF.
set_output_delay -clock word -max 3.50 [get_ports out_valid]
set_load .100 [get_ports out_valid]
for {set i 0} {$i<36} {incr i} {
    set pin [get_ports [format {out_value[%d]} $i]]
    set_output_delay -clock word -max 3.50 $pin
    set_load .100 $pin
}
set_input_transition -max 0.25 [get_ports in_base*]
