`timescale 1ps/1ps
module tb;
    reg clk=0,rst_n=0;
    reg [127:0] in_data=0;
    reg in_valid=0,inject=0,x_valid=0;
    reg [31:0] x=0;
    wire in_ready,rx_start,rx_valid,rx_error,x_take,fault,out_valid,commit;
    wire [127:0] tx_data,rx_data;
    wire [127:0] wire_data = tx_data ^ (inject ? 128'h2 : 0);
    wire [28:0] out_value;
    wire [4:0] out_exp;
    tx send(.*);
    rx receive_word(.*);
    stream engine(.*);

    reg err=0,valid=0,last=0,ef,ev,el;
    reg [28:0] value=0;
    reg [4:0] exp=0;
    reg [64:0] expected;
    wire bad,ready,final_row;
    reg [4:0] base,restore;
`ifdef FULL
    wire [64:0] result;
`else
    wire [40:0] result;
`endif
    integer f,n,live=0,start,i,seen=0,inputs=0,outputs=0;
    string mode;
    fold dut(.clk(clk),.rst_n(rst_n),
       .in_valid(live?out_valid:valid),.in_commit(live?commit:last),
       .in_fault(live?fault:err),.in_value(live?out_value:value),.in_exp(live?out_exp:exp),
`ifndef FULL
       .in_base(base),
`endif
       .fault(bad),.out_valid(ready),.out_last(final_row),.out_value(result));
`ifdef FULL
    wire [69:0] actual={{5{result[64]}},result};
`else
    // External scoreboard models shared output rescaling with guard bits.
    wire [69:0] actual={{29{result[40]}},result} << restore;
`endif
    always #3000 clk=~clk;
    initial begin
        if (!$value$plusargs("mode=%s",mode)) $fatal(1,"mode");
        f=$fopen({mode,".hex"},"r");
        if (!f || $fscanf(f,"%d %d %d",n,live,start)!=3) $fatal(1,"header");
        repeat (6) @(negedge clk);
        rst_n=1;
        for (i=0;i<n;i=i+1) begin
            if ($test$plusargs("dump") && i==start) begin
                $dumpfile({mode,".vcd"});
                $dumpvars(0,dut);
            end
            if ($test$plusargs("dump") && i==start+274) begin
                $display("ACTIVITY cycles=274 inputs=%0d outputs=%0d",inputs,outputs);
                $finish;
            end
            if ($fscanf(f,"%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                    in_valid,in_data,inject,x,x_valid,err,valid,value,exp,last,ef,ev,el,expected,base,restore)!=16)
                $fatal(1,"data");
            #1500;
            if (live && (fault!==err || out_valid!==valid || commit!==last ||
                (valid && (out_value!==value || out_exp!==exp)))) $fatal(1,"upstream cycle %0d",i);
            #3000;
            if (bad!==ef || ready!==ev || final_row!==el || (ev && actual!=={{5{expected[64]}},expected}))
                $fatal(1,"%s cycle %0d fault %b/%b valid %b/%b last %b/%b %h/%h",
                       mode,i,bad,ef,ready,ev,final_row,el,result,expected);
            if (i>=start) begin
                inputs=inputs+valid;
                outputs=outputs+ready;
            end
            seen=seen+ready;
            #1500;
        end
        $display("PASS %s cycles=%0d outputs=%0d fault=%b",mode,n,seen,bad);
        $finish;
    end
endmodule
