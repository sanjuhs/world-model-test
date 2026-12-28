`timescale 1ps/1ps
module tb;
    reg clk = 0, start_pair;
    reg [255:0] coded;
    reg [31:0] flags;
    wire [255:0] decoded;
    reg [543:0] words [0:255];
    integer i;
    string file, mode;
    always #4000 clk = ~clk;
    unpack dut (.*);
    initial begin
        if (!$value$plusargs("file=%s",file)) $fatal(1,"need file");
        $readmemh({file,".hex"}, words);
        // Prime the pipeline with one full final plane block.
        for (i = -8; i < 256; i = i+1) begin
            if (i == 0) begin
                $dumpfile({file,".vcd"});
                $dumpvars(0, dut);
            end
            start_pair = (i & 7) < 2;
            {coded, flags} = words[i & 255][543:256];
            #5000;
            if (^decoded === 1'bx || decoded !== words[i & 255][255:0])
                $fatal(1,"Bad decoded word %0d", i);
            #3000;
        end
        $display("PASS words=256 bits=65536");
        $finish;
    end
endmodule
