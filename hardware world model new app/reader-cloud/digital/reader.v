// A tag is formed by the FIRST serial bit of lanes 0 through 15.
// Other bits on control beats are zero. Data beats carry all 128 payload bits.
module tx(input clk, rst_n, in_valid, input [127:0] in_data,
          output in_ready, output reg [127:0] tx_data);
    reg body, escaped;
    reg [7:0] count;
    wire [15:0] tag;
    genvar i;
    generate for (i=0;i<16;i=i+1) begin : prefix
        assign tag[i]=in_data[4*i];
    end endgenerate
    wire reserved = (tag[15:2] == 14'h2ca5);
    wire need_escape = reserved && !escaped;
    assign in_ready = body && !need_escape;
    wire pass = in_valid && in_ready;
    // 00 start, 01 escape, 10 abort, 11 forbidden.
    wire marker = body || in_valid;
    wire [15:0] control = {14'h2ca5,!in_valid,body && in_valid};
    integer j;
    reg [127:0] symbol;
    always @* begin
        symbol = 0;
        for (j=0;j<16;j=j+1) symbol[j*4]=control[j] && marker;
    end
    always @(posedge clk) begin
        tx_data <= pass ? (in_data ^ (escaped ? 128'h100 : 128'b0)) : symbol;
        if (!rst_n || !in_valid) begin
            body<=0; escaped<=0; count<=0;
        end else if (!body) begin
            body<=1; escaped<=0; count<=0;
        end else if (need_escape) begin
            escaped<=1;
        end else begin
            escaped<=0; count<=count+1'b1;
            if (count==135) body<=0;
        end
    end
endmodule

module rx(input clk, rst_n, input [127:0] wire_data,
          output reg [127:0] rx_data, output reg rx_valid, rx_start, rx_error);
    reg body, escaped, first;
    reg [7:0] count;
    wire [15:0] tag;
    genvar i;
    generate for (i=0;i<16;i=i+1) begin : prefix
        assign tag[i]=wire_data[4*i];
    end endgenerate
    wire control = tag[15:2]==14'h2ca5;
    wire comma = control && tag[1:0]==0;
    wire prefix_ok = control && tag[1:0]==1 && !escaped;
    wire bad_escape = escaped && tag[15:2]!=14'h2ca4;
    wire accept = body && !control && !bad_escape;
    always @(posedge clk) begin
        rx_data <= wire_data ^ (escaped ? 128'h100 : 128'b0);
        rx_valid <= accept;
        rx_start <= first && accept;
        rx_error <= body && ((control && !prefix_ok) || bad_escape);
        if (!rst_n) begin
            body<=0; escaped<=0; count<=0; first<=0;
            rx_valid<=0; rx_start<=0; rx_error<=0;
        end else if (comma) begin
            body<=1; escaped<=0; count<=0; first<=1;
        end else if (accept) begin
            if (count==135) body<=0;
            count<=count+1'b1; first<=0; escaped<=0;
        end else if (body && prefix_ok) begin
            escaped<=1;
        end else begin
            body<=0; escaped<=0; first<=0;
        end
    end
endmodule
