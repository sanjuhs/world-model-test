`timescale 1ns/1ps
// CPU file holds one expected base per independent 96-read burst. Force gaps
// across page, tile and trio boundaries. No hierarchical DUT access.
module test_address;
    reg clk=0,rst_n=0,start=0,issue=0;
    reg [4:0] first,span,stride;
    reg [11:0] trios;
    wire valid_address,done;
    wire [3:0] bank;
    wire [7:0] addr;
    address_seq dut(.*);
    integer file,scenarios,s,t,j,reads=0,holds=0,base;
    task automatic cycle;
        begin
            #3; clk=1; #3; clk=0;
        end
    endtask
    task automatic check_addr(input integer expected);
        begin
            if(valid_address!==1 || done!==0 || {bank,addr}!==expected[11:0] || bank>10)
                $fatal(1,"address mismatch session=%0d trio=%0d word=%0d",s,t,j);
        end
    endtask
    initial begin
        file=$fopen("trace.txt","r");
        if(!file || $fscanf(file,"%d",scenarios)!=1) $fatal(1,"missing CPU trace");
        cycle();
        rst_n=1;
        // Reset in the middle of a burst to discard both counters and lookahead.
        first=21; span=28; stride=20; trios=2; start=1;
        cycle(); start=0; issue=1;
        repeat(67) cycle();
        rst_n=0; cycle();
        if(valid_address!==0 || done!==0) $fatal(1,"reset");
        rst_n=1; start=1; trios=0; issue=0; cycle();
        if(valid_address!==0 || done!==1) $fatal(1,"empty launch");
        for(s=0;s<scenarios;s=s+1) begin
            if($fscanf(file,"%d %d %d %d",first,span,stride,trios)!=4) $fatal(1,"header");
            start=1; issue=0; cycle();
            start=0;
            first=0; span=1; stride=0; // catch unfrozen descriptor inputs
            for(t=0;t<trios;t=t+1) begin
                if($fscanf(file,"%d",base)!=1) $fatal(1,"missing base");
                for(j=0;j<96;j=j+1) begin
                    check_addr(base+j);
                    if((j+13*t+s)%37==0 || (t%9==0 && (j==31 || j==63 || j==95))) begin
                        issue=0;
                        repeat(2) begin
                            cycle();
                            check_addr(base+j);
                            holds=holds+1;
                        end
                    end
                    issue=1; cycle();
                    reads=reads+1;
                end
            end
            if(valid_address!==0 || done!==1) $fatal(1,"completion");
        end
        issue=0; cycle();
        if(valid_address!==0 || done!==0) $fatal(1,"idle");
        $display("PASS sessions=%0d reads=%0d holds=%0d",scenarios,reads,holds);
        $finish;
    end
endmodule
