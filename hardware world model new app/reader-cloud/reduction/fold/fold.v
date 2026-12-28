// One 64-element subtotal per valid cycle in block-major row order.
// Commit must accompany the 64th subtotal. An error poisons the input
// until reset, but earlier committed frames can finish draining.
module fold(
    input wire clk, rst_n, in_valid, in_commit, in_fault,
    input wire signed [28:0] in_value,
    input wire [4:0] in_exp,
    output reg fault, out_valid, out_last,
    output wire signed [64:0] out_value
);
    reg [5:0] count;
    wire malformed = (in_commit != (in_valid && count == 63)) ||
       (in_valid && (in_exp==0 || in_exp==31 || in_value[28]!=in_value[27]));
    wire accept = rst_n && !fault && !in_fault && !malformed && in_valid;
    reg [4:0] valid;
    reg [5:0] idx0, idx1, idx2, idx3, idx4;
    reg signed [27:0] value0;
    reg [4:0] shift0;
    reg [59:0] accum [0:7];
    reg [59:0] a1,b1;
    reg [39:0] a2,b2;
    reg [19:0] a3,b3;
    reg [20:0] lo2;
    reg [40:0] lo3;
    reg [59:0] sum4;
    reg [2:0] row;
    reg drain;
    reg [59:0] result;
    assign out_value = {{5{result[59]}},result};
    always @(posedge clk) begin
        if (!rst_n) begin
            count <= 0;
            fault <= 0;
            valid <= 0;
            row <= 0;
            drain <= 0;
            out_valid <= 0;
            out_last <= 0;
        end else begin
            fault <= fault || in_fault || malformed;
            valid <= {valid[3:0],accept};
            if (accept) count <= count+1;
            if (valid[4] && idx4==63) begin
                drain <= 1;
                row <= 0;
            end else if (drain) begin
                row <= row+1;
                if (row==7) drain <= 0;
            end
            out_valid <= drain;
            out_last <= drain && row==7;
        end

        // Registered shifter operands. Unaccepted samples never write accum.
        if (in_valid) begin
            idx0 <= count;
            value0 <= in_value[27:0];
            shift0 <= in_exp-1;
        end
        if (valid[0]) begin
            idx1 <= idx0;
            a1 <= {{32{value0[27]}},value0} << shift0;
            b1 <= (idx0[5:3]==0) ? 60'd0 : accum[idx0[2:0]];
        end
        if (valid[1]) begin
            idx2 <= idx1;
            lo2 <= {1'b0,a1[19:0]} + {1'b0,b1[19:0]};
            a2 <= a1[59:20];
            b2 <= b1[59:20];
        end
        if (valid[2]) begin
            idx3 <= idx2;
            lo3[19:0] <= lo2[19:0];
            lo3[40:20] <= {1'b0,a2[19:0]} + {1'b0,b2[19:0]} + lo2[20];
            a3 <= a2[39:20];
            b3 <= b2[39:20];
        end
        if (valid[3]) begin
            idx4 <= idx3;
            sum4[39:0] <= lo3[39:0];
            sum4[59:40] <= a3 + b3 + lo3[40];
        end
        if (valid[4]) accum[idx4[2:0]] <= sum4;
        // The earliest overwrite of row i by the next frame is on this read edge.
        if (drain) result <= accum[row];
    end
endmodule
