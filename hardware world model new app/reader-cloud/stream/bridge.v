// Related clocks. The rising edge of slow_clk is centered halfway between
// two consecutive clk rising edges. Both clock domains reset together.
module bridge(
    input wire clk, slow_clk, rst_n, rx_valid, rx_start, rx_error,
    input wire [127:0] rx_data,
    output reg [383:0] staged,
    output reg [2:0] valid,
    output wire [2:0] start,
    output reg abort
);
    reg [1:0] turn;
    reg [7:0] physical;
    reg [2:0] sent, seen;
    reg [383:0] holding;
    reg bad;
    always @(posedge clk) begin
        if (!rst_n) begin
            turn <= 0;
            physical <= 0;
            bad <= 0;
        end else begin
            if (rx_error || (rx_valid && rx_start != (physical == 0))) bad <= 1;
            if (rx_valid) begin
                turn <= turn == 2 ? 0 : turn+1;
                physical <= physical == 135 ? 0 : physical+1;
            end
        end
    end

    genvar k;
    generate for (k=0; k<3; k=k+1) begin : slot
        reg [7:0] logical_word;
        always @(posedge clk) begin
            if (!rst_n) sent[k] <= 0;
            else if (rx_valid && turn == k) begin
                holding[128*k +:128] <= rx_data;
                sent[k] <= !sent[k];
            end
        end
        always @(posedge slow_clk) begin
            if (!rst_n) begin
                seen[k] <= 0;
                valid[k] <= 0;
                logical_word <= 0;
            end else begin
                staged[128*k +:128] <= holding[128*k +:128];
                seen[k] <= sent[k];
                valid[k] <= sent[k] != seen[k];
                if (valid[k]) logical_word <= logical_word == 135 ? 0 : logical_word+1;
            end
        end
        assign start[k] = valid[k] && logical_word == 0;
    end endgenerate
    always @(posedge slow_clk) abort <= rst_n && bad;
endmodule
