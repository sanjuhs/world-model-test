`timescale 1ps/1ps
module tb;
    reg clk = 0, rst_n = 0, valid = 0, first = 0;
    reg [31:0] w = 0;
    reg [63:0] x = 0;
    wire out_valid;
    wire signed [23:0] acc;
    dot dut(.clk(clk), .rst_n(rst_n), .valid(valid), .first(first),
            .w(w), .x(x), .acc(acc), .out_valid(out_valid));
    always #2000 clk = ~clk;

    reg [119:0] words [0:2047];
    reg prev_valid = 0;
    reg signed [23:0] expected = 0;
    integer i;
    string mode;

    task tick(input en, start, input [31:0] weights, input [63:0] activations,
              input signed [23:0] result);
    begin
        valid = en; first = start; w = weights; x = activations;
        @(posedge clk); #350;
        if (out_valid !== prev_valid || acc !== expected)
            $fatal(1, "beat=%0d expected valid=%b acc=%d got %b %d",
                   i, prev_valid, expected, out_valid, acc);
        prev_valid = en;
        if (en) expected = result;
    end
    endtask

    task replay(input integer n);
    begin
        if (mode == "idle") tick(0, 0, 0, 0, 0);
        else tick(1, n % 512 == 0, words[n][119:88], words[n][87:24], words[n][23:0]);
    end
    endtask

    initial begin
        if (!$value$plusargs("mode=%s",mode)) mode = "random";
        if (mode != "idle") $readmemh({mode,".hex"}, words);
        repeat (3) @(posedge clk);
        #350;
        if (acc !== 0 || out_valid !== 0) $fatal(1, "reset");
        rst_n = 1;
        // All 4096 products at +1024 exercise the sign guard bit.
        for (i = 0; i < 512; i = i+1)
            tick(1, i == 0, {8{4'h8}}, {8{8'h80}}, (i+1)*8192);
        tick(0, 1, 0, 0, 0);
        tick(1, 1, {8{4'h8}}, {8{8'h7f}}, -8128);
        tick(0, 0, 0, 0, 0);
        tick(1, 0, {8{4'h1}}, {8{8'h80}}, -9152);
        tick(0, 0, 0, 0, 0);
        // Clear stale state before idle, then warm the last row and prime.
        tick(1, 1, 0, 0, 0);
        for (i = 1536; i < 2048; i = i+1) replay(i);
        replay(0);
        if ($test$plusargs("dump")) begin
            $dumpfile({mode,".vcd"});
            $dumpvars(0, dut);
        end
        for (i = 0; i < 2048; i = i+1) replay((i+1)%2048);
        $display("PASS mode=%s cycles=2048 MACs=%0d",mode,mode == "idle" ? 0 : 16384);
        $finish;
    end
endmodule
