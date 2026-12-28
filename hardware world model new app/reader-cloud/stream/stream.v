// One registered 32-lane x 4 phase receive interface. No RX backpressure.
// Each frame is 8 blocks. Each block has 8 FP16 scales then 16 weight beats.
// Each result is signed out_value * 2^(out_exp-25). Consume only on out_valid.
// Commit all 64 results together. A fault requires reset and frame replay.
module stream (
    input wire clk, rst_n,
    input wire [127:0] rx_data,
    input wire rx_start, rx_valid, rx_error,
    input wire [31:0] x,
    input wire x_valid,
    output wire x_take,
    output reg fault,
    output reg out_valid,
    output reg signed [28:0] out_value,
    output reg [4:0] out_exp,
    output wire commit
);
    reg [7:0] index_in;
    reg [4:0] pos;
    reg [1:0] depth;
    reg [127:0] q0, q1, scales_next, scales;
    wire [127:0] word_in = (depth != 0) ? q0 : rx_data;
    wire take = (rx_valid || depth != 0) && ((pos == 0) || x_valid);
    wire [7:0] invalid_scale;
    genvar i;
    generate for (i=0; i<8; i=i+1) begin : check
        assign invalid_scale[i] = word_in[16*i+15] || (&word_in[16*i+10 +: 5]);
    end endgenerate
    wire bad = rx_error || (rx_valid && (rx_start != (index_in == 0))) ||
               (rx_valid && depth == 2 && !take) ||
               (take && pos == 0 && |invalid_scale);
    wire stop = !rst_n || fault || bad;
`ifdef PIPELINE
    // A bad metadata word cannot take x. X values paid on other errors
    // are discarded with the transaction, so an abort has no wide fanout.
    assign x_take = take && pos != 0 && rst_n && !fault && !rx_error;
`else
    assign x_take = take && pos != 0 && !stop;
`endif

    // Fall-through two-word FIFO. Metadata needs no activation vector.
    always @(posedge clk) begin
        fault <= rst_n && (bad || fault);
`ifdef PIPELINE
        if (!rst_n || fault) begin
`else
        if (stop) begin
`endif
            depth <= 0;
            index_in <= 0;
            pos <= 0;
        end else begin
            if (rx_valid) index_in <= (index_in == 135) ? 0 : index_in+1;
            if (take) begin
                pos <= (pos == 16) ? 0 : pos+1;
                if (pos == 0) scales_next <= word_in;
            end
            case ({rx_valid,take})
                2'b10: begin
                    if (depth == 0) q0 <= rx_data;
                    else q1 <= rx_data;
                    depth <= depth+1;
                end
                2'b01: begin
                    if (depth == 2) q0 <= q1;
                    depth <= depth-1;
                end
                2'b11: begin
                    if (depth == 1) q0 <= rx_data;
                    if (depth == 2) begin q0 <= q1; q1 <= rx_data; end
                end
            endcase
        end
    end

    // Four signed products per output row. Broadcast x to all eight rows.
    reg [2:0] valid_pipe, first_pipe, last_pipe;
    wire publish = valid_pipe[2] && last_pipe[2];
    reg [2:0] row;
    reg drain;
    reg [127:0] scale_out;
    wire [143:0] sum_out;
`ifdef PIPELINE
    reg [127:0] w_mul;
    reg [31:0] x_mul;
    reg start_word, end_word, word_valid;
    always @(posedge clk) begin
        w_mul <= word_in;
        x_mul <= x;
        start_word <= pos == 1;
        end_word <= pos == 16;
        word_valid <= x_take;
    end
`else
    wire [127:0] w_mul = word_in;
    wire [31:0] x_mul = x;
    wire start_word = pos == 1;
    wire end_word = pos == 16;
    wire word_valid = x_take;
`endif
    generate for (i=0; i<8; i=i+1) begin : dot
        reg signed [11:0] m0, m1, m2, m3;
        reg signed [12:0] s0, s1;
        reg signed [13:0] part;
        reg signed [17:0] acc, held;
`ifdef PIPELINE
        wire signed [17:0] sum = acc + part;
`else
        wire signed [17:0] sum = (first_pipe[2] ? 18'sd0 : acc) + part;
`endif
        always @(posedge clk) begin
            m0 <= $signed(w_mul[16*i+0 +: 4]) * $signed(x_mul[7:0]);
            m1 <= $signed(w_mul[16*i+4 +: 4]) * $signed(x_mul[15:8]);
            m2 <= $signed(w_mul[16*i+8 +: 4]) * $signed(x_mul[23:16]);
            m3 <= $signed(w_mul[16*i+12 +: 4]) * $signed(x_mul[31:24]);
            s0 <= m0+m1;
            s1 <= m2+m3;
            part <= s0+s1;
`ifdef PIPELINE
            // Metadata guarantees a bubble between adjacent blocks.
            if (valid_pipe[1] && first_pipe[1]) acc <= 0;
            else
`endif
            if (valid_pipe[2]) acc <= sum;
            if (publish) held <= sum;
        end
        assign sum_out[18*i +: 18] = held;
    end endgenerate

    always @(posedge clk) begin
        valid_pipe <= stop ? 3'b0 : {valid_pipe[1:0], word_valid};
        first_pipe <= {first_pipe[1:0], start_word};
        last_pipe <= {last_pipe[1:0], end_word};
        if (valid_pipe[2] && first_pipe[2]) scales <= scales_next;
        if (stop) begin
            row <= 0;
            drain <= 0;
        end else if (publish) begin
            row <= 0;
            drain <= 1;
            scale_out <= scales;
        end else if (drain) begin
            if (row == 7) drain <= 0;
            else row <= row+1;
        end
    end

    // Share one pipelined exact integer x positive binary16 significand unit.
    // Subnormal significands use exponent field 1 without an implicit one.
    wire [15:0] s = scale_out[16*row +: 16];
    reg signed [17:0] a;
    reg [10:0] b;
    reg [4:0] e0, e1, e2;
    reg [2:0] v;
    reg [14:0] p00;
    reg [13:0] p01;
    reg signed [14:0] p10;
    reg signed [13:0] p11;
    reg [19:0] low;
    reg signed [19:0] high;
    reg [5:0] result_idx;
`ifdef PIPELINE
    reg [11:0] middle;
    reg [8:0] bottom, top;
    reg [4:0] e3;
    reg finishing;
`endif
    always @(posedge clk) begin
        a <= sum_out[18*row +: 18];
        b <= {|s[14:10], s[9:0]};
        e0 <= (|s[14:10]) ? s[14:10] : 1;
        p00 <= a[8:0] * b[5:0];
        p01 <= a[8:0] * b[10:6];
        p10 <= $signed(a[17:9]) * $signed({1'b0,b[5:0]});
        p11 <= $signed(a[17:9]) * $signed({1'b0,b[10:6]});
        e1 <= e0;
        low <= p00 + (p01 << 6);
        high <= p10 + (p11 <<< 6);
        e2 <= e1;
`ifdef PIPELINE
        // Only eleven columns overlap in this shift-add. Register the carry.
        middle <= low[19:9] + high[10:0];
        bottom <= low[8:0];
        top <= high[19:11];
        out_value <= {top + middle[11],middle[10:0],bottom};
        e3 <= e2;
        out_exp <= e3;
        finishing <= !stop && v[2];
        out_valid <= !stop && finishing;
`else
        out_value <= $signed({1'b0,low}) + (high <<< 9);
        out_exp <= e2;
        out_valid <= !stop && v[2];
`endif
        v <= stop ? 3'b0 : {v[1:0],drain};
        if (stop) result_idx <= 0;
        else if (out_valid) result_idx <= result_idx+1;
    end
    assign commit = out_valid && result_idx == 63;
endmodule
