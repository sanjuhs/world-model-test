`timescale 1ns/1ps
// File-driven pin test. Only the addressed bank returns new data, one edge
// after issue. Unwritten banks start unknown. No internal DUT state is read.
module test_group;
`ifdef UNPACKED
    localparam N=14, W=96;
`else
    localparam N=11, W=128;
`endif
    reg clk=0, rst_n, valid_address;
    reg [2:0] take;
    reg [3:0] bank;
    reg [N*W-1:0] q;
    wire [N-1:0] ceb;
    wire [287:0] x;
    wire fault, issue, ready;
    groupfeed dut(.*);
    reg [W-1:0] reply;
    reg [287:0] want_x;
    reg want_ready, want_issue, want_fault;
    reg [N-1:0] want_ceb;
    integer file, n, cycles, i, got, delivered=0, requests=0;

    initial begin
        file=$fopen("trace.txt","r");
        if(!file || !$value$plusargs("cycles=%d",cycles)) $fatal(1,"missing trace");
        for(n=0;n<cycles;n=n+1) begin
            got=$fscanf(file,"%d %d %d %d %h %d %d %d %h\n",
                        rst_n,valid_address,bank,take,reply,
                        want_ready,want_issue,want_fault,want_x);
            if(got!=9) $fatal(1,"bad trace at cycle %0d",n);
            #2;
            want_ceb={N{1'b1}};
            if(want_issue) want_ceb[bank]=0;
            if(ceb!==want_ceb || issue!==want_issue)
                $fatal(1,"issue or bank enable at cycle %0d",n);
            if(rst_n && ready!==want_ready) $fatal(1,"ready at cycle %0d",n);
            if(rst_n && !want_fault) for(i=0;i<3;i=i+1) if(take[i]) begin
                if(x[96*i+:96]!==want_x[96*i+:96])
                    $fatal(1,"out of order at cycle %0d engine %0d",n,i);
                delivered=delivered+1;
            end
            #1; clk=1;
            if(issue) begin
                q[bank*W+:W]<=reply;
                requests=requests+1;
            end
            #2;
            if(fault!==want_fault) $fatal(1,"fault at cycle %0d",n);
            #1; clk=0;
        end
        $fclose(file);
        $display("PASS width=%0d cycles=%0d requests=%0d checked=%0d",W,cycles,requests,delivered);
        $finish;
    end
endmodule
