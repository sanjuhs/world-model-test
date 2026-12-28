// Exact local fold with a row-wide base supplied on the first eight samples.
// Each input represents value * 2^(exp-25). The output integer is scaled
// by 2^(base-25). All groups for one row must use the same offline base.
module fold(
    input wire clk, rst_n, in_valid, in_commit, in_fault,
    input wire signed [28:0] in_value,
    input wire [4:0] in_exp, in_base,
    output reg fault, out_valid, out_last,
    output wire signed [40:0] out_value
);
    reg [5:0] count;
`ifdef SHIFTBASE
    // One 40-bit gated shift register, loaded only on eight initial beats.
    // The first data pass uses in_base directly while this row table fills.
    reg [39:0] storage;
    wire [4:0] bases [0:7];
    genvar k;
    generate for(k=0;k<8;k=k+1) begin : unpack
        assign bases[k]=storage[5*k+:5];
    end endgenerate
`else
    reg [4:0] bases [0:7];
`endif
    wire first_block = count[5:3]==0;
    wire [4:0] base = first_block ? in_base : bases[count[2:0]];
    wire [5:0] amount = {1'b0,in_exp}-{1'b0,base};
    wire malformed = (in_commit != (in_valid && count == 63)) ||
       (in_valid && (in_exp==0 || in_exp==31 || in_value[28]!=in_value[27] ||
                     base==0 || amount>5));
    wire accept = rst_n && !fault && !in_fault && !malformed && in_valid;
    reg [4:0] valid;
    reg [5:0] idx0, idx1, idx2, idx3, idx4;
    reg signed [27:0] value0;
    reg [2:0] shift0;
    reg [35:0] accum [0:7];
    reg [35:0] a1,b1;
    reg [23:0] a2,b2;
    reg [11:0] a3,b3;
    reg [12:0] lo2;
    reg [24:0] lo3;
    reg [35:0] sum4;
    reg [2:0] row;
    reg drain;
    reg [35:0] result;
    assign out_value = {{5{result[35]}},result};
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
`ifdef SHIFTBASE
        if (in_valid && first_block) storage <= {in_base, storage[39:5]};
`else
        if (in_valid && first_block) bases[count[2:0]] <= in_base;
`endif
        if (in_valid) begin
            idx0 <= count;
            value0 <= in_value[27:0];
            shift0 <= amount[2:0];
        end
        if (valid[0]) begin
            idx1 <= idx0;
            a1 <= {{8{value0[27]}},value0} << shift0;
            b1 <= (idx0[5:3]==0) ? 36'd0 : accum[idx0[2:0]];
        end
        if (valid[1]) begin
            idx2 <= idx1;
            lo2 <= {1'b0,a1[11:0]} + {1'b0,b1[11:0]};
            a2 <= a1[35:12];
            b2 <= b1[35:12];
        end
        if (valid[2]) begin
            idx3 <= idx2;
            lo3[11:0] <= lo2[11:0];
            lo3[24:12] <= {1'b0,a2[11:0]} + {1'b0,b2[11:0]} + lo2[12];
            a3 <= a2[23:12];
            b3 <= b2[23:12];
        end
        if (valid[3]) begin
            idx4 <= idx3;
            sum4[23:0] <= lo3[23:0];
            sum4[35:24] <= a3 + b3 + lo3[24];
        end
        if (valid[4]) accum[idx4[2:0]] <= sum4;
        if (drain) result <= accum[row];
    end
endmodule
