// Minimal synchronous 256 by 128 array for offline tests.
// Only full-word writes and ordinary reads are implemented here.
module ics55_ecos_sram_256x128_m4 (
    input wire [7:0] A, input wire CEB, CLK, GWEB, MARE,
    input wire [3:0] MAR, input wire [127:0] D, WEB, output reg [127:0] Q);
    reg [127:0] mem[0:255];
    always @(posedge CLK) if (!CEB) begin
        if(MARE || MAR!=0 || WEB!=0) $fatal(1,"unsupported mode");
        if(!GWEB) mem[A]<=D;
        else Q<=mem[A];
    end
endmodule
