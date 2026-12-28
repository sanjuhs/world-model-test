`timescale 1ps/1ps
module three;
    reg clk=0, slow_clk=0, rst_n=0;
    reg [127:0] rom [0:1631];
    reg [31:0] act [0:1535];
    reg [43:0] expected [0:767];
    integer ptr=0, elapsed=0, phase=0, dropped=0, failcase=0;
    integer fetched [0:2], results [0:2];
    string mode;
    always #1000 clk=~clk;
    initial begin #2000; forever begin slow_clk=~slow_clk; #3000; end end
    reg go=0;
    wire in_valid = go && ptr < 1632 && !(failcase && ptr==61);
    wire [127:0] in_data = in_valid ? rom[ptr] : 0;
    wire in_ready,rx_valid,rx_error,rx_start,abort;
    wire [127:0] tx_data, rx_data;
    wire [127:0] wire_data = tx_data;
    wire [383:0] staged;
    wire [2:0] valid, start, fault;
    tx source(.*);
    rx endpoint(.*);
    bridge cross_clock(.*);
    always @(posedge clk) begin
        if (in_valid) elapsed <= elapsed+1;
        if (in_valid && in_ready) ptr <= ptr+1;
    end
    genvar k;
    generate for (k=0;k<3;k=k+1) begin : mac
        wire [31:0] vector = (fetched[k] < 512) ? act[512*k+fetched[k]] : 0;
        wire take,ov,commit;
        wire [28:0] value;
        wire [4:0] exp;
        stream engine(.clk(slow_clk), .rst_n(rst_n), .rx_data(staged[128*k+:128]),
            .rx_valid(valid[k]), .rx_start(start[k]), .rx_error(abort),
            .x(vector), .x_valid(1'b1), .x_take(take), .fault(fault[k]),
            .out_valid(ov), .out_value(value), .out_exp(exp), .commit(commit));
        always @(posedge slow_clk) begin
            if (!rst_n) begin
                fetched[k] <= 0;
                results[k] <= 0;
            end else begin
                if (take) fetched[k] <= fetched[k]+1;
                if (ov) begin
                    if (results[k]>=256 ||
                        {3'b0,commit,3'b0,exp,3'b0,value} !== expected[256*k+results[k]])
                        $fatal(1,"bad result group %d index %d", k,results[k]);
                    results[k] <= results[k]+1;
                end
                if (!failcase && fault[k]) $fatal(1,"unexpected abort");
            end
        end
    end endgenerate
    integer j;
    initial begin
        if (!$value$plusargs("mode=%s",mode)) $fatal(1,"need mode");
        if (!$value$plusargs("phase=%d",phase)) phase=0;
        failcase=$test$plusargs("abort");
        if (mode=="quiet") begin
            repeat(12) @(negedge clk);
            #100; rst_n=1;
            repeat (48) @(negedge clk);
            $dumpfile("quiet.vcd");
            $dumpvars(0,cross_clock);
            repeat (1644) @(negedge clk);
            if (fault!==0 || valid!==0) $fatal(1,"quiet");
            $display("PASS 3-way quiet");
            $finish;
        end
        $readmemh({mode,".rom"},rom);
        $readmemh({mode,".act"},act);
        $readmemh({mode,".expected"},expected);
        repeat(12+phase) @(negedge clk);
        #100; rst_n=1; go=1;
        if ($test$plusargs("dump")) begin
            repeat (411) @(negedge clk);
            $dumpfile({mode,".vcd"});
            $dumpvars(0,cross_clock);
        end
        if ($test$plusargs("dump")) begin
            repeat (822) @(negedge clk);
            $display("PASS 3-way activity %s",mode);
            $finish;
        end
        repeat (1720) @(negedge clk);
        if (failcase) begin
            if (fault!==3'b111) $fatal(1,"abort lost");
            $display("PASS 3-way abort");
        end else begin
            if (ptr!=1632 || fault!==0 || elapsed!=(mode=="mixed"?1652:1644))
                $fatal(1,"bad traffic ptr=%d fault=%b cycles=%d",ptr,fault,elapsed);
            for (j=0;j<3;j=j+1)
                if (fetched[j]!=512 || results[j]!=256) $fatal(1,"lost group %d",j);
            $display("PASS 3-way %s phase=%0d wire_cycles=%0d results=768 MACs=49152",mode,phase,elapsed);
        end
        $finish;
    end
endmodule
