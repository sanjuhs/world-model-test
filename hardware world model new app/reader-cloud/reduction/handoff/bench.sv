`timescale 1ps/1ps
// Measure a complete steady-state group window, including the parity beat.
module pace;
    reg clk=0,slow_clk=0,rst_n=0;
    always #1000 clk=~clk;
    initial begin #2000; forever begin slow_clk=~slow_clk; #3000; end end
    reg [127:0] rom [0:1643], expected [0:1631];
    reg [7:0] coding [0:11];
    integer period,phase,ptr=0,fast=0,epochs=0,approved=0;
    integer seen[0:2],total=0,k,at;
    string name,file;
    // Per trio, 3 frames × (1 comma + 137 body/trailer) fast cycles.
    wire in_valid=rst_n && epochs<3 && fast%(period*3)<414;
    wire [7:0] in_mask=in_valid?coding[ptr/137]:0;
    wire [127:0] in_data=in_valid?rom[ptr]:0;
    wire [127:0] tx_data,rx_data;
    wire [127:0] wire_data=tx_data;
    wire in_ready,rx_valid,rx_start,rx_error,commit,abort;
    wire [383:0] staged;
    wire [2:0] valid,start;
    tx source(.*);
    rx endpoint(.*);
    bridge dut(.*);
    always @(posedge clk) if (rst_n) begin
        if(rx_error!==0) $fatal(1,"corrupt");
        if(commit) approved<=approved+1;
        if(in_valid && in_ready) begin
            if(ptr==1643) ptr<=0;
            else ptr<=ptr+1;
        end
        if(fast==period*12-1) begin
            fast<=0;
            epochs<=epochs+1;
        end else fast<=fast+1;
    end
    always @(posedge slow_clk) if(rst_n) begin
        if(abort!==0) $fatal(1,"abort");
        for(k=0;k<3;k=k+1) if(valid[k]) begin
            at=k+3*(seen[k]%544);
            if(expected[at]!==staged[128*k+:128] || start[k]!==(seen[k]%136==0))
                $fatal(1,"data/start error %d %d",k,seen[k]);
            seen[k]=seen[k]+1;
            total=total+1;
        end
    end
    initial begin
        if(!$value$plusargs("mode=%s",name)||!$value$plusargs("period=%d",period)||
           !$value$plusargs("phase=%d",phase)) $fatal(1,"arguments");
        if(!$value$plusargs("vcd=%s",file)) file="";
        for(k=0;k<3;k=k+1)seen[k]=0;
        $readmemh({name,".wire"},rom);
        $readmemh({name,".mask"},coding);
        $readmemh({name,".rom"},expected);
        repeat(12+phase) @(negedge clk);
        #100; rst_n=1;
        repeat(period*12) @(negedge clk);
        if(file!="") begin
            $dumpfile(file);
            $dumpvars(0,dut);
        end
        repeat(period*12) @(negedge clk);
        if(file!="") $dumpoff;
        repeat(period*12+48) @(negedge clk);
        if(total!=4896 || approved!=36 || ptr!=0 || seen[0]!=1632 || seen[1]!=1632 || seen[2]!=1632)
           $fatal(1,"accounting %d %d %d",total,approved,ptr);
        $display("PASS,%0s,%0d,%0d,%0d,%0d",name,period,phase,total,approved);
        $finish;
    end
endmodule
