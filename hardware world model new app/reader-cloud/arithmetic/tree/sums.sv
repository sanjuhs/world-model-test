`timescale 1ps/1ps
module sums;
    localparam i=0;
    reg [15:0] w_mul;
    reg [31:0] x_mul;
    reg word_valid=1;
    reg [2:0] valid_pipe=1;
    reg clk=0;
    `include "row.vh"
    integer lane,wcode,xcode,n,count=0,refsum,wa,xa;
    reg [31:0] rnd=32'h584a643b;
    task advance;
        begin
            rnd=rnd^(rnd<<13);
            rnd=rnd^(rnd>>17);
            rnd=rnd^(rnd<<5);
        end
    endtask
    task automatic trial(input [15:0] w, input [31:0] x);
        integer k;
        reg signed [17:0] combined;
        begin
            w_mul=w; x_mul=x;
            refsum=0;
            for(k=0;k<4;k=k+1) begin
                wa=$signed(w[4*k+:4]); xa=$signed(x[8*k+:8]);
                refsum=refsum+wa*xa;
            end
            #1; clk=1; #1; clk=0; #1;
            // The fused accumulator appends four extra constant one bits
            // to add0, allowing carry from column 13 to cancel the offset.
            combined={4'hf,add0}+{4'd0,add1};
            if ($signed(combined)!==refsum) $fatal(1,"extended add %0d",count);
            clk=1; #1; clk=0; #1;
            if ($signed(part)!==refsum) $fatal(1,"dot %0d",count);
            count=count+1;
        end
    endtask
    initial begin
        for(lane=0;lane<4;lane=lane+1)
            for(wcode=0;wcode<16;wcode=wcode+1)
                for(xcode=0;xcode<256;xcode=xcode+1)
                    trial(wcode<<(4*lane),xcode<<(8*lane));
        trial(16'h8888,32'h80808080);
        trial(16'h8888,32'h7f7f7f7f);
        trial(16'h7777,32'h80808080);
        trial(16'hffff,32'hffffffff);
        for(n=0;n<8192;n=n+1) begin
            advance(); w_mul=rnd[15:0]; advance(); trial(w_mul,rnd);
        end
        $display("PASS independent dots=%0d",count);
        $finish;
    end
endmodule
