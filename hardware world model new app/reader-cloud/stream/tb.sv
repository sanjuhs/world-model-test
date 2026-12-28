`timescale 1ps/1ps
module tb;
    reg clk = 0, rst_n = 0;
    reg [127:0] in_data, expected_w;
    reg in_valid, inject, x_valid;
    reg [31:0] x;
    wire in_ready, rx_start, rx_valid, rx_error, x_take, fault, out_valid, commit;
    wire [127:0] tx_data, rx_data;
    wire [127:0] wire_data = tx_data ^ (inject ? 128'h2 : 0);
    wire [28:0] out_value;
    wire [4:0] out_exp;
    tx send(.*);
    rx receive_word(.*);
    stream dut(.*);
    integer f, count, first, last, i, dump;
    reg er, ev, es, ee, et, ef, eo, ec;
    reg [28:0] value;
    reg [4:0] exp;
    string mode;
    parameter HALF = 1000;
    always #(HALF) clk = ~clk;
    initial begin
        if (!$value$plusargs("mode=%s",mode)) $fatal(1,"mode");
        f = $fopen({mode,".hex"},"r");
        if (!f || $fscanf(f,"%d %d %d",count,first,last) != 3) $fatal(1,"vectors");
        dump = $test$plusargs("dump");
        in_valid=0; in_data=0; inject=0; x=0; x_valid=0;
        repeat (6) @(negedge clk);
        rst_n=1;
        for (i=0; i<count; i=i+1) begin
            if (dump && i==first) begin
                $dumpfile({mode,".vcd"});
                $dumpvars(0,dut);
            end
            if (dump && i==last) begin
                $display("VCD cycles=%0d", last-first);
                $finish;
            end
            if ($fscanf(f,"%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h",
                 in_valid,in_data,er,inject,ev,expected_w,es,ee,x,x_valid,et,ef,eo,value,exp,ec) != 16)
                $fatal(1,"unreadable vector");
            #(HALF/2);
            if ((in_valid && in_ready!==er) || rx_valid!==ev || rx_start!==es ||
                rx_error!==ee || (ev && rx_data!==expected_w) || x_take!==et)
                $fatal(1,"handshake %0d, rx_valid=%b/%b start=%b/%b err=%b/%b take=%b/%b",
                       i,rx_valid,ev,rx_start,es,rx_error,ee,x_take,et);
            #(HALF);
            if (fault!==ef || out_valid!==eo || commit!==ec ||
                 (eo && (out_value!==value || out_exp!==exp)))
                $fatal(1,"result %0d fault=%b/%b valid=%b/%b commit=%b/%b product=%h/%h exp=%h/%h",
                       i,fault,ef,out_valid,eo,commit,ec,out_value,value,out_exp,exp);
            #(HALF/2);
        end
        $display("PASS %s cycles=%0d",mode,count);
        $finish;
    end
endmodule
