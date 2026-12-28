`timescale 1ps/1ps
module exact;
    reg [7:0] x;
    reg [31:0] w;
    wire [95:0] result;
    grouped dut(x,w,result);
    integer a,b,row,signed_w,checks=0;
    reg signed [11:0] expected;
    initial begin
        for(a=-128;a<=127;a=a+1) begin
            x=a;
            for(b=0;b<16;b=b+1) begin
                for(row=0;row<8;row=row+1) w[4*row+:4]=(b+3*row)%16;
                #1;
                for(row=0;row<8;row=row+1) begin
                    signed_w=(b+3*row)%16;
                    if(signed_w>=8) signed_w=signed_w-16;
                    expected=a*signed_w;
                    if(result[12*row+:12]!==expected)
                        $fatal(1,"x=%0d w=%0d lane=%0d",a,signed_w,row);
                    checks=checks+1;
                end
            end
        end
        $display("PASS %0d independent products",checks);
        $finish;
    end
endmodule
