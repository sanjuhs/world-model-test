// Single 72-word buffer. A vector starts at cycle S with 0..2 cycles
// of skew per lane. Each lane writes eight samples by S+9 inclusive.
// The output register presents entries 0..71 at S+10+wait_slots..S+81+wait_slots.
// Each 60-bit two's-complement sample is sign extended on output.
module packer(
    input wire clk,rst_n,start,
    input wire [6:0] wait_slots,
    input wire [8:0] in_valid,
    input wire [539:0] in_word,
    output wire [64:0] out_word,
    output reg out_valid, out_last, busy, fault
);
    reg [7:0] timer;
    reg [71:0] rd;
    reg [3:0] used[0:8];
    reg [59:0] mem[0:71];
    reg [59:0] result;
    wire taking = start || (busy && timer!=0 && !(|rd));
    wire launch = busy && timer==1;
    wire [8:0] invalid;
    wire [8:0] complete;
    wire [59:0] selected;
    genvar a,b,k;
    generate
        for(a=0;a<9;a=a+1) begin : lanes
            wire [3:0] index = start ? 0 : used[a];
            assign invalid[a] = in_valid[a] && (!taking || index[3]);
            assign complete[a] = used[a]==8 || (used[a]==7 && in_valid[a]);
            always @(posedge clk) begin
                if(!rst_n) used[a]<=0;
                else if(start || in_valid[a]) used[a]<=index+in_valid[a];
            end
            for(b=0;b<8;b=b+1) begin : capture
                always @(posedge clk)
                    if(in_valid[a] && index==b) mem[a*8+b]<=in_word[60*a+:60];
            end
        end
        for(k=0;k<60;k=k+1) begin : bitmux
            wire [71:0] terms;
            for(b=0;b<72;b=b+1) begin : term
                assign terms[b]=mem[b][k] & rd[b];
            end
            assign selected[k]=|terms;
        end
    endgenerate
    always @(posedge clk) begin
        if(!rst_n) begin
            busy<=0;
            timer<=0;
            rd<=0;
            fault<=0;
            out_valid<=0;
            out_last<=0;
        end else begin
            if((start && (busy || wait_slots>114)) || |invalid || (launch && !(&complete)))
                fault<=1;
            if(start) begin
                busy<=1;
                timer<=wait_slots+9;
            end else if(timer!=0) timer<=timer-1;
            if(launch || |rd) rd<={rd[70:0], launch};
            if(rd[71]) busy<=0;
            out_valid<=|rd;
            out_last<=rd[71];
        end
        if(|rd) result<=selected;
    end
    wire [64:0] extended={{5{result[59]}},result};
`ifdef PHYSICAL
    genvar z;
    generate for (z=0;z<65;z=z+1) begin : outbuf
        BUFX4H7R link(.A(extended[z]),.Y(out_word[z]));
    end endgenerate
`else
    assign out_word=extended;
`endif
endmodule
