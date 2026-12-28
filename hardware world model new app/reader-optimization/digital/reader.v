// Shared phase, gated word storage. Sample out_data only when out_valid is high.
// No serializer clock crosses into the deserializer's synchronous domain.
module reader #(parameter LANES = 16) (
    input wire clk, rst_n, input wire [LANES*8-1:0] in_data,
    input wire in_valid, output wire in_ready,
    output reg [LANES-1:0] tx_data, output wire tx_clk,
    input wire [LANES-1:0] rx_data, input wire rx_clk,
    output reg [LANES*8-1:0] out_data,
    output reg out_valid, frame_error
);
    reg [9:0] tx_phase, rx_phase;
    reg [LANES*8-1:0] tx_word;
    reg active, first_zero, receive;
    assign in_ready = rst_n && tx_phase[0];
    assign tx_clk = ~clk;
    integer i, j, k;
    always @(posedge clk) begin
        if (!rst_n) begin
            tx_phase <= 1;
            active <= 0;
            tx_data <= 0;
        end else begin
            tx_phase <= {tx_phase[8:0],tx_phase[9]};
            if (tx_phase[0]) active <= in_valid;
            for (i = 0; i < LANES; i = i+1)
                tx_data[i] <= active && (tx_phase[1] || |(tx_word[i*8 +: 8] & tx_phase[9:2]));
        end
        if (!rst_n || (in_valid && tx_phase[0])) tx_word <= rst_n ? in_data : 0;
    end
    always @(posedge rx_clk) begin
        if (!rst_n) begin
            rx_phase <= 1;
            first_zero <= 0;
            receive <= 0;
            frame_error <= 0;
            out_valid <= 0;
        end else begin
            rx_phase <= {rx_phase[8:0],rx_phase[9]};
            if (rx_phase[0]) first_zero <= !(|rx_data);
            if (rx_phase[1]) receive <= first_zero && (&rx_data);
            frame_error <= rx_phase[1] && (!first_zero || ((|rx_data) && !(&rx_data)));
            out_valid <= rx_phase[9] && receive;
        end
        for (k = 0; k < 8; k = k+1)
            if (!rst_n || (rx_phase[k+2] && receive))
                for (j = 0; j < LANES; j = j+1)
                    out_data[8*j+k] <= rst_n && rx_data[j];
    end
endmodule
