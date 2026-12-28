// One 96-bit vector per SRAM request. Return q is sampled one cycle after
// issue. Prime for two cycles before continuous consume. A full queue does
// not issue on a simultaneous pop, so consume never drives bank enables.
module pack(input wire clk, rst_n, valid_address, consume,
            input wire [95:0] q,
            output wire issue,ready,output wire [95:0] data,
            output reg fault);
    reg [95:0] a, b, c;
    reg [2:0] wr;
    reg [1:0] rd;
    reg [1:0] count;  // complete 96-bit vectors, excluding pending
    reg pending;
    wire [2:0] incoming = {1'b0,count} + pending;
    assign issue = rst_n && valid_address && incoming < 3'd3;
    assign ready = |count;
    assign data = rd[1] ? c : (rd[0] ? b : a);
    wire pop = consume && ready;

    // Unreset data is invisible unless ready. Each slot has its own enable.
    always @(posedge clk) begin
        if (pending && wr[0]) a <= q;
        if (pending && wr[1]) b <= q;
        if (pending && wr[2]) c <= q;
        if (!rst_n) begin
            count <= 0;
            pending <= 0;
            wr <= 3'b001;
            rd <= 2'b00;
            fault <= 0;
        end else begin
            pending <= issue;
            if (pending) wr <= {wr[1:0],wr[2]};
            if (pop) rd <= {rd[0],!(|rd)};
            count <= incoming[1:0] - pop;
            if (incoming > 3'd3 || (consume && !ready)) fault <= 1;
        end
    end
endmodule
