// Source-synchronous, frame-aligned digital endpoints. No CDC between domains.
module reader (
    input wire clk,
    input wire rst_n,
    input wire [63:0] in_data,
    input wire in_valid,
    output wire in_ready,
    output reg [7:0] tx_data,
    output wire tx_clk,
    input wire [7:0] rx_data,
    input wire rx_clk,
    output reg [63:0] out_data,
    output reg out_valid,
    output reg frame_error
);
    reg [3:0] tx_phase, rx_phase;
    reg tx_active, rx_active, first_zero;
    reg [63:0] tx_word;
    reg [55:0] rx_word;
    integer i, j;

    assign tx_clk = ~clk;
    assign in_ready = rst_n && tx_phase == 0;

    // One input handshake per ten bit clocks. An idle slot is all zeros.
    always @(posedge clk) begin
        if (!rst_n) begin
            tx_phase <= 0;
            tx_active <= 0;
            tx_data <= 0;
            tx_word <= 0;
        end else begin
            tx_phase <= tx_phase == 9 ? 0 : tx_phase + 1'b1;
            if (tx_phase == 0) begin
                tx_active <= in_valid;
                tx_data <= 0;
                if (in_valid) tx_word <= in_data;
            end else if (tx_phase == 1) begin
                tx_data <= {8{tx_active}};
            end else begin
                for (i = 0; i < 8; i = i + 1) begin
                    tx_data[i] <= tx_word[8*i];
                    tx_word[8*i +: 8] <= {1'b0, tx_word[8*i+1 +: 7]};
                end
            end
        end
    end

    // The external channel returns the forwarded clock with the data.
    // Synchronous reset establishes slot boundaries, not clock recovery.
    always @(posedge rx_clk) begin
        if (!rst_n) begin
            rx_phase <= 0;
            rx_active <= 0;
            first_zero <= 0;
            rx_word <= 0;
            frame_error <= 0;
            out_valid <= 0;
            out_data <= 0;
        end else begin
            rx_phase <= rx_phase == 9 ? 0 : rx_phase + 1'b1;
            frame_error <= 0;
            out_valid <= 0;
            if (rx_phase == 0) begin
                first_zero <= rx_data == 0;
            end else if (rx_phase == 1) begin
                rx_active <= first_zero && (&rx_data);
                frame_error <= !first_zero || (rx_data != 0 && rx_data != 8'hff);
            end else if (rx_active) begin
                for (j = 0; j < 8; j = j + 1) begin
                    if (rx_phase == 9)
                        out_data[8*j +: 8] <= {rx_data[j], rx_word[7*j +: 7]};
                    else
                        rx_word[7*j +: 7] <= {rx_data[j], rx_word[7*j+1 +: 6]};
                end
                out_valid <= rx_phase == 9;
            end
        end
    end
endmodule
