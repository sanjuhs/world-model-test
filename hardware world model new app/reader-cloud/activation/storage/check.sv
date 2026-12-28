`timescale 1ns/1ps
module check;
    localparam ITEMS=2688, READS=3*ITEMS, WORDS=READS*4/3;
    reg clk=0, rst_n=0, fill=0, consume=0;
    always #3 clk=~clk;
    reg [127:0] pattern [0:ITEMS-1];
    integer requests=0, sent=0, addr=0, pre=0, mode=0, cycles=0;
    wire issue,ready,fault;
    wire [95:0] data;
    wire [127:0] q[0:10];
    wire [11:0] next_addr=((requests/12*53+173)%224)*12+(requests%12);
    wire [11:0] a=fill ? addr[11:0] : next_addr;
    reg [3:0] bank;
    always @(posedge clk) if(issue) bank<=a[11:8];
    genvar k;
    generate for(k=0;k<11;k=k+1) begin: mem
        wire enable=(fill || issue) && (a[11:8]==k);
        ics55_ecos_sram_256x128_m4 s(.A(a[7:0]),.CEB(!enable),.CLK(clk),.D(pattern[addr]),
            .GWEB(!fill),.MAR(4'b0),.MARE(1'b0),.WEB(128'b0),.Q(q[k]));
    end endgenerate
    pack dut(.clk(clk),.rst_n(rst_n),.valid_address(requests<READS),
             .consume(consume),.q(q[bank]),.issue(issue),.ready(ready),.data(data),.fault(fault));
    function [31:0] sample(input integer idx);
        integer block_no,offset;
        begin
            block_no=(idx/48*53+173)%224;
            offset=idx%48;
            sample=pattern[12*block_no+offset/4][32*(offset%4)+:32];
        end
    endfunction
    integer i,underrun=0;
    initial begin
        if(!$value$plusargs("mode=%d",mode)) $fatal(1,"mode");
        if(!$value$plusargs("pre=%d",pre)) $fatal(1,"pre");
        for(i=0;i<ITEMS;i=i+1)
            pattern[i]={i[31:0],i[31:0]^32'h75ac2201,~i[31:0],i[31:0]*32'hd3b5};
        repeat(3) @(negedge clk);
        fill=1;
        for(i=0;i<ITEMS;i=i+1) begin
            addr=i;
            @(negedge clk);
        end
        fill=0;
        rst_n=1;
        while(sent<WORDS && cycles<2*WORDS) begin
            consume=(cycles>=pre && (mode==0 || (cycles%17!=4 && cycles%101>6)));
            @(posedge clk);
            if(issue) requests<=requests+1;
            if(consume) begin
                if(!ready) underrun=underrun+1;
                else begin
                    if(data!=={sample(3*sent+2),sample(3*sent+1),sample(3*sent)})
                        $fatal(1,"word mismatch %d",sent);
                    sent=sent+1;
                end
            end
            cycles=cycles+1;
            @(negedge clk);
        end
        if(sent!=WORDS || requests!=READS || ready || dut.pending || dut.count!=0)
            $fatal(1,"unconsumed words");
        if(fault!==(underrun!=0)) $fatal(1,"error detection");
        if(mode==0 && underrun!=(pre<2 ? 2-pre : 0)) $fatal(1,"unexpected underrun");
        if(mode==1 && underrun) $fatal(1,"stalled case");
        $display("TRACE,%0d,%0d,%0d,%0d,%0d,%0d,%0d",mode,pre,cycles,requests,sent,underrun,fault);
        $finish;
    end
endmodule
