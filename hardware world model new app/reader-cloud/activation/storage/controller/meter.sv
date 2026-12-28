`timescale 1ps/1ps
module meter;
    reg clk=0,rst_n=0,consume=0,valid_address=0;
    always #3000 clk=~clk;
    reg [127:0] mem [0:2687];
    reg [1407:0] q=0;
    integer req=0,sent=0,start_read,start_sent,i,k,seed;
    wire issue,ready,fault;
    wire [95:0] data;
    wire [10:0] ceb;
    wire [11:0] address=((req/12*53+173)%224)*12+(req%12);
    wire [3:0] bank=address[11:8];
    string mode;
    feeder dut(.*);
    function [31:0] sample(input integer z);
        sample=mem[((z/48*53+173)%224)*12+z%48/4][32*(z%4)+:32];
    endfunction
    always @(posedge clk) if(rst_n) begin
        if(fault!==0) $fatal(1,"state fault");
        if(ceb!==(~({11{issue}} & (11'b1<<bank)))) $fatal(1,"bank mismatch");
        if(issue) begin
            q[128*bank+:128]<=mem[address];
            req<=req+1;
        end
        if(consume) begin
            if(ready!==1 || data!=={sample(3*sent+2),sample(3*sent+1),sample(3*sent)})
                $fatal(1,"result %0d",sent);
            sent<=sent+1;
        end
    end
    initial begin
        if(!$value$plusargs("mode=%s",mode)) $fatal(1,"need mode");
        seed=4731;
        for(i=0;i<2688;i=i+1) begin
            mem[i]={$random(seed),$random(seed),$random(seed),$random(seed)};
            if(mode=="small") for(k=0;k<16;k=k+1)
                mem[i][8*k+:8]={{4{mem[i][8*k+3]}},mem[i][8*k+:4]};
            if(mode=="zeros") mem[i]=0;
        end
        repeat(5) @(negedge clk);
        rst_n=1; valid_address=1;
        repeat(2) @(negedge clk);
        for(i=0;i<274;i=i+1) begin
            consume=(i%137<136 && i%137%17!=0);
            @(negedge clk);
        end
        if(mode=="quiet") begin
            consume=0;
            valid_address=0;
            repeat(12) @(negedge clk);
        end
        start_read=req; start_sent=sent;
        if($test$plusargs("dump")) begin
            $dumpfile({mode,".vcd"});
            $dumpvars(0,dut);
        end
        for(i=0;i<548;i=i+1) begin
            consume=(mode!="quiet" && i%137<136 && i%137%17!=0);
            @(negedge clk);
        end
        if(fault!==0 || sent-start_sent!=(mode=="quiet"?0:512)
            || req-start_read!=(mode=="quiet"?0:384)) $fatal(1,"window mismatch");
        $display("PASS %s reads=%0d received=%0d cycles=548",mode,req-start_read,sent-start_sent);
        $finish;
    end
endmodule
