`timescale 1ps/1ps
module tb;
    reg clk=0, rst_n=0, run=0;
    reg [63:0] in_data=0;
    wire take;
    wire [3:0] tx_data;
    wire [127:0] wire_data;
    gear dut(.*);
    frontend link(.clk(clk),.tx_data({124'd0,tx_data}),.fault(128'd0),.wire_data(wire_data));
    always #1000 clk=~clk;

    localparam N=13248;
    reg [3:0] gold [0:N-1];
    reg [63:0] words [0:N/16-1];
    integer p,i,j,cycles,cursor=0,requests=0,accepted=0,checked=0,wire_checked=0;
    integer idle;
    reg [3:0] expected=0,previous=0,check=0;
    string source,mode,name;
    always @(negedge clk) begin
        check=previous;
        previous=expected;
        #400;
        if(checked>1) begin
            if(wire_data[3:0]!==check) $fatal(1,"serial mismatch %h %h",wire_data[3:0],check);
            wire_checked=wire_checked+1;
        end
    end

    // Start just after a falling edge. Test the request before the rising
    // edge, then sample registered data. Change the word immediately after
    // acceptance, independent of paused clocks.
    task automatic drive(input active,input reset_n);
        integer boundary;
        begin
            rst_n=reset_n;
            run=active;
            in_data=words[((cursor+15)/16)%(N/16)];
            if(!reset_n) cursor=0;
            if(cursor%16==0) in_data=words[cursor/16];
            boundary=active && reset_n && cursor%16==0;
            expected=active && reset_n ? gold[cursor] : 4'd0;
            #800;
            if(take!==boundary[0]) $fatal(1,"take %d %b",cursor,take);
            @(posedge clk); #50;
            if(tx_data!==expected) $fatal(1,"data %d %h %h",cursor,tx_data,expected);
            requests=requests+boundary;
            checked=checked+1;
            if(active && reset_n) begin
                accepted=accepted+1;
                cursor=(cursor+1)%N;
            end
            @(negedge clk); #1;
        end
    endtask

    initial begin
        if(!$value$plusargs("p=%d",p)||!$value$plusargs("mode=%s",mode)) $fatal(1,"options");
        source=mode;
        if(mode=="quiet" || mode=="stress") source="random";
        $readmemh({source,".hex"},words);
        $readmemh({source,".gold"},gold);
        repeat(3) @(negedge clk); #1;
        if(mode=="stress") begin
            for(i=0;i<16;i=i+1) begin
                drive(0,0);
                for(j=0;j<i;j=j+1) drive(1,1);
                repeat(2) drive(0,1);
                repeat(19) drive(1,1);
            end
            for(i=0;i<2048;i=i+1) drive((i*97)%17>4,i%127!=0);
            repeat(3) drive(0,1);
            $display("STRESS,%0d,%0d,%0d,%0d",checked,requests,accepted,wire_checked);
            $finish;
        end
        idle=mode=="quiet";
        cycles=32*3*p;
        // Warm up one full, periodic traffic window. Drain before quiet.
        for(i=0;i<cycles;i=i+1) drive(i%(3*p)<414,1);
        if(cursor || requests!=N/16 || accepted!=N) $fatal(1,"warmup");
        if(idle) repeat(4) drive(0,1);
        requests=0; accepted=0;
        if($value$plusargs("dump=%s",name)) begin
            $dumpfile(name);
            $dumpvars(0,dut);
        end
        for(i=0;i<cycles;i=i+1) drive(!idle && i%(3*p)<414,1);
        if(cursor || requests!=(idle?0:N/16) || accepted!=(idle?0:N)) $fatal(1,"meter");
        $display("METER,%s,%0d,%0d,%0d,%0d",mode,p,cycles,requests,accepted);
        if($test$plusargs("long")) begin
            repeat(3) drive(0,1);
            if(wire_checked<2*cycles) $fatal(1,"phase");
            $display("SERIAL,%0d",wire_checked);
        end
        $finish;
    end
endmodule
