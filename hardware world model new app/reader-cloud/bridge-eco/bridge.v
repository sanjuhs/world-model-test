// Related 2 ns and 6 ns clocks, slow rise 1 ns after fast rise.
// The digital receiver must reset with this bridge, before the first comma.
module bridge(
    input wire clk, slow_clk, rst_n, rx_valid, rx_start, rx_error,
    input wire [127:0] rx_data,
    output reg [383:0] staged,
    output reg [2:0] valid, start,
    output reg abort
);
    reg [1:0] turn;
    reg [7:0] physical;
    reg [2:0] sent, seen, write_slot;
    reg [127:0] captured;
    reg [383:0] holding;
    reg bad, run_fast, run_slow;
    always @(posedge clk) begin
        run_fast <= rst_n;
        captured <= rx_data;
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
    always @(posedge slow_clk) begin
        run_slow <= run_fast;
        abort <= run_slow && bad;
    end
    genvar k;
    generate for (k=0; k<3; k=k+1) begin : slot
        reg [7:0] logical_word;
        wire incoming = sent[k] != seen[k];
        always @(posedge clk) begin
            write_slot[k] <= rst_n && rx_valid && turn == k;
            if (!run_fast) sent[k] <= 0;
            else if (write_slot[k]) sent[k] <= !sent[k];
            if (write_slot[k]) holding[128*k +:128] <= captured;
        end
        always @(posedge slow_clk) begin
            staged[128*k +:128] <= holding[128*k +:128];
            if (!run_slow) begin
                seen[k] <= 0;
                valid[k] <= 0;
                start[k] <= 0;
                logical_word <= 0;
            end else begin
                seen[k] <= sent[k];
                valid[k] <= incoming;
                // Counter consumes the previous registered word. Start is sampled on valid.
                start[k] <= valid[k] ? logical_word==135 : logical_word==0;
                if (valid[k]) logical_word <= logical_word == 135 ? 0 : logical_word+1;
            end
        end
    end endgenerate
endmodule
