// Downstream of a 137-beat version of the receiver. Only the first 136
// accepted beats go to speculative computation. Sample decisions on clk.
module integrity(input clk, rst_n, rx_valid, rx_start, rx_error,
                 input [127:0] rx_data,
                 output payload_valid, output reg commit, reject);
    reg [127:0] partial;
    reg [7:0] left;
    reg active, pending, abort;
    wire last = (left==1);
    assign payload_valid = rx_valid && !rx_error && (rx_start || (active && !last));
    always @(posedge clk) begin
        commit <= rst_n && pending && !(|partial);
        reject <= rst_n && (abort || (pending && (|partial)));
    end
    always @(posedge clk) begin
        pending<=0;
        abort<=0;
        if (!rst_n) begin
            active<=0; left<=0;
        end else if (rx_error) begin
            active<=0; abort<=1;
        end else if (rx_valid && rx_start) begin
            active<=1; left<=136; abort<=active;
        end else if (rx_valid && active) begin
            left<=left-1'b1;
            if (last) begin active<=0; pending<=1; end
        end
        if (rx_valid)
            partial <= rx_data ^ (rx_start ? 128'h0 : partial);
    end
endmodule
