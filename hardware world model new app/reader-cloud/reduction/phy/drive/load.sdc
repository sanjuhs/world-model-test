set bus [get_ports {rx_data* rx_valid rx_start rx_error}]
set_load 0.050 $bus
set_output_delay -clock core -max 0.900 $bus
