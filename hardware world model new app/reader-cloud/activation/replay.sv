`timescale 1ps/1ps
module replay;
    reg clk=0, slow_clk=0, rst_n=0, go=0;
    always #1000 clk=~clk;
    initial begin #2000; forever begin slow_clk=~slow_clk; #3000; end end
    reg [127:0] rom [0:1631];
    reg [95:0] act [0:511];
    reg [43:0] expected [0:2303];
    integer ptr=0, elapsed=0, phase=0, words=0, conflicts=0, stale=0;
    integer fetched[0:2], results[0:8];
    string mode;
    wire in_valid=go && ptr<1632;
    wire [127:0] in_data=in_valid ? rom[ptr] : 0;
    wire in_ready,rx_valid,rx_start,rx_error,abort;
    wire [127:0] tx_data,rx_data,wire_data;
    assign wire_data=tx_data;
    wire [383:0] staged;
    wire [2:0] valid,start,take;
    wire [8:0] fault;
    tx source(.*);
    rx endpoint(.*);
    bridge cross_clock(.*);
    always @(posedge clk) begin
        if (in_valid) elapsed <= elapsed+1;
        if (in_valid && in_ready) ptr <= ptr+1;
    end
    wire [95:0] data=words<512 ? act[words] : 96'b0;
    wire [287:0] x;
    wire read_en,error;
    share feeder(.clk(slow_clk), .rst_n(rst_n), .take(take), .data(data),
                 .read_en(read_en), .x(x), .error(error));
    integer i;
    always @(posedge slow_clk) if (rst_n) begin
        if(error || |fault || abort) $fatal(1,"stream or activation overflow");
        if(read_en) words <= words+1;
        if((take[0] && take[1] && fetched[0]!=fetched[1]) ||
           (take[0] && take[2] && fetched[0]!=fetched[2]) ||
           (take[1] && take[2] && fetched[1]!=fetched[2])) conflicts<=conflicts+1;
        for(i=0;i<3;i=i+1) if(take[i]) begin
            if(x[96*i+:96] !== act[fetched[i]]) $fatal(1,"bad activation");
            if(data !== act[fetched[i]]) stale=stale+1;
            fetched[i]<=fetched[i]+1;
        end
    end
    genvar k,p;
    generate for (k=0;k<3;k=k+1) begin: stripe
        for(p=0;p<3;p=p+1) begin: position
            localparam J=3*k+p;
            wire need,ov,commit;
            wire [28:0] value;
            wire [4:0] exp;
            stream engine(.clk(slow_clk),.rst_n(rst_n),.rx_data(staged[128*k+:128]),
                .rx_valid(valid[k]),.rx_start(start[k]),.rx_error(abort),
                .x(x[96*k+32*p+:32]),.x_valid(1'b1),.x_take(need),.fault(fault[J]),
                .out_valid(ov),.out_value(value),.out_exp(exp),.commit(commit));
            if(p==0) assign take[k]=need;
            always @(posedge slow_clk) begin
                if (!rst_n) results[J]<=0;
                else begin
                    if (need!==take[k]) $fatal(1,"replica skew");
                    if (ov) begin
                        if(results[J]>=256 ||
                           {3'b0,commit,3'b0,exp,3'b0,value} !== expected[256*J+results[J]])
                            $fatal(1,"bad result %d index %d",J,results[J]);
                        results[J]<=results[J]+1;
                    end
                end
            end
        end
    end endgenerate
    integer j;
    initial begin
        if(!$value$plusargs("mode=%s",mode)) $fatal(1,"missing mode");
        if(!$value$plusargs("phase=%d",phase)) $fatal(1,"missing phase");
`ifdef METER
        if(mode=="quiet") begin
            act[0]=0;
            repeat(12) @(negedge clk);
            #100; rst_n=1;
            repeat(24) @(negedge slow_clk);
            $dumpfile("quiet.vcd");
            $dumpvars(0,feeder);
            repeat(548) @(negedge slow_clk);
            if (words!=0 || error!==0 || take!==0) $fatal(1,"idle");
            $display("METER quiet cycles=548 reads=0");
            $finish;
        end
`endif
        $readmemh({mode,".rom"},rom);
        $readmemh("shared.act",act);
        $readmemh({mode,".expected"},expected);
        for(j=0;j<3;j=j+1) fetched[j]=0;
        repeat(12+phase) @(negedge clk);
        #100; rst_n=1; go=1;
`ifdef METER
        if ($test$plusargs("meter")) begin
            @(negedge slow_clk);
            while(read_en!==1'b1) @(negedge slow_clk);
            $dumpfile({mode,".vcd"});
            $dumpvars(0,feeder);
            repeat(548) @(negedge slow_clk);
            if(words!=512 || error!==0) $fatal(1,"incorrect count in window");
            $display("METER %s cycles=548 reads=%0d",mode,words);
            $finish;
        end
`endif
        repeat(3350) @(negedge clk);
        if (ptr!=1632 || words!=512 || conflicts==0 || stale==0) $fatal(1,"bad count");
        for(j=0;j<3;j=j+1) if(fetched[j]!=512) $fatal(1,"lost activation");
        for(j=0;j<9;j=j+1) if(results[j]!=256) $fatal(1,"lost result");
        $display("OK,%s,%0d,%0d,%0d,%0d,%0d,2304",mode,phase,elapsed,words,conflicts,stale);
        $finish;
    end
endmodule

// Provoke a third outstanding word with an illegally stalled engine.
module fault_tb;
    reg clk=0,rst_n=0;
    wire error;
    always #1 clk=~clk;
    share f(.clk(clk),.rst_n(rst_n),.take(3'b011),.data(96'b0),.error(error));
    initial begin
        @(negedge clk); rst_n=1;
        @(negedge clk); if(error!==0) $fatal(1,"early fault");
        @(negedge clk); if(error!==1) $fatal(1,"missed overflow");
        $display("PASS activation overflow detected");
        $finish;
    end
endmodule
