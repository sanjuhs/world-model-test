`timescale 1ps/1ps
// Standalone adaptation of ../path/path.sv with a pre-masked ROM source.
// inject=1..3 flips bit 99 of the selected trailer in the first trio.
module path;
    reg clk=0,slow_clk=0,rst_n=0;
    always #1000 clk=~clk;
    initial begin #2000; forever begin slow_clk=~slow_clk; #3000; end end
    integer ptr=0,fast=0,phase,period,launched=0;
    integer t0[0:3],end_wire[0:3];
    integer waits[0:3];
    string mode;
    reg [127:0] rom[0:1643];
    reg [7:0] masks[0:11];
    reg [127:0] damage=0;
    wire commit;
    integer inject=0, approved=0, failed=0;
    integer stamp[0:3];
    reg [95:0] act[0:511];
    reg [127:0] memory[0:383];
    reg [64:0] expected[0:287],peer[0:287],merged[0:287];
    wire in_valid=rst_n && ptr<(inject==0 ? 1644 : 411) && fast>=(ptr/411)*period*3;
    wire [127:0] in_data=in_valid?rom[ptr]:0;
    wire [7:0] in_mask=in_valid?masks[ptr/137]:0;
    wire in_ready,rx_valid,rx_start,rx_error,abort;
    wire [127:0] tx_data,rx_data; wire [127:0] wire_data=tx_data^damage;
    wire [383:0] staged;
    wire [2:0] valid,start,take;
    tx source(.*);
    rx endpoint(.*);
    bridge crossing(.*);
    always @(posedge clk) if (rst_n) begin
        fast<=fast+1;
        damage <= (inject!=0 && in_ready && ptr==137*inject-1) ? 128'd1<<99 : 0;
        if(commit) begin
            if(approved%3==2) begin
                stamp[approved/3]=$time;
                if($time-end_wire[approved/3]!=8000) $fatal(1,"commit timing");
                $display("APPROVE,%0d,%0d,%0d",approved/3,$time,$time-end_wire[approved/3]);
            end
            approved<=approved+1;
        end
        if(inject==0 && rx_error!==0) $fatal(1,"unexpected rejection");
        if(in_valid && ptr==launched*411) begin
            t0[launched]=$time;
            launched=launched+1;
        end
        if(in_valid && in_ready) begin
            if(ptr%411==410) end_wire[ptr/411]=$time;
            ptr<=ptr+1;
        end
    end

    // Functional single-cycle 128-bit memory, two banks used for four vectors.
    reg [1407:0] q=0;
    integer req=0;
    wire [3:0] bank=req/256;
    wire [10:0] ceb;
    wire issue,ready,feeder_error;
    wire [287:0] x;
    groupfeed feeder(.clk(slow_clk),.rst_n(rst_n),.valid_address(req<384),
        .take(take),.bank(bank),.q(q),.ceb(ceb),.issue(issue),.ready(ready),
        .fault(feeder_error),.x(x));
    integer ap[0:2],a;
    always @(posedge slow_clk) if (rst_n) begin
        if((abort!==0 && !inject) || feeder_error!==0) $fatal(1,"upstream fault");
        if(inject && abort && !failed) begin
            failed<=1;
            $display("ABORT,%0d,%0d,%0d",inject,$time,approved);
        end
        if(issue) begin
            if(ceb!==~(11'b1<<bank) || req>=384) $fatal(1,"enable");
            q[128*bank+:128]<=memory[req];
            req<=req+1;
        end
        for(a=0;a<3;a=a+1) if(take[a]) begin
            if(x[96*a+:96]!==act[ap[a]]) $fatal(1,"activation %d:%d",a,ap[a]);
            ap[a]<=ap[a]+1;
        end
    end

    wire [8:0] fv,fl;
    wire [539:0] data;
    genvar k,p;
    generate for(k=0;k<3;k=k+1) begin: stripe
        for(p=0;p<3;p=p+1) begin: position
            localparam J=k*3+p;
            wire need,ov,commit,fault,bad;
            wire [28:0] value;
            wire [4:0] exp;
            stream engine(.clk(slow_clk),.rst_n(rst_n),.rx_data(staged[128*k+:128]),
                .rx_valid(valid[k]),.rx_start(start[k]),.rx_error(abort),
                .x(x[96*k+32*p+:32]),.x_valid(1'b1),.x_take(need),.fault(fault),
                .out_valid(ov),.out_value(value),.out_exp(exp),.commit(commit));
            if(p==0) assign take[k]=need;
            wire [64:0] result;
            fold local_sum(.clk(slow_clk),.rst_n(rst_n),.in_valid(ov),.in_commit(commit),
                .in_fault(fault),.in_value(value),.in_exp(exp),.fault(bad),
                .out_valid(fv[J]),.out_last(fl[J]),.out_value(result));
            assign data[60*J+:60]=result[59:0];
            integer index=0;
            always @(posedge slow_clk) if(rst_n) begin
                if (need!==take[k] || (!inject && (fault!==0 || bad!==0))) $fatal(1,"engine or fold %d",J);
                if(fv[J]) begin
                    if (result!==expected[(index/8)*72+J*8+index%8] || fl[J]!=(index%8==7))
                        $fatal(1,"fold mismatch %d:%d",J,index);
                    if(index%8==0 || index%8==7)
                        $display("LANE,%0d,%0d,%0d,%0d",index/8,J,index%8,$time);
                    index<=index+1;
                end
            end
        end
    end endgenerate

    reg prev=0;
    integer burst=0;
    wire capture=(|fv) && !prev;
    wire [6:0] dwell=waits[burst%4];
    wire [64:0] word,ring_out;
    wire pv,pl,busy,pfault,rv,mismatch;
    packer store(.clk(slow_clk),.rst_n(rst_n),.start(capture),.wait_slots(dwell),
        .in_valid(fv),.in_word(data),.out_word(word),.out_valid(pv),.out_last(pl),
        .busy(busy),.fault(pfault));
    integer sent=0;
    wire [11:0] tag=sent/72;
    wire [11:0] returned;
    hop #(.W(65)) node(.clk(slow_clk),.rst_n(rst_n),.step(1'b1),
        .ring_valid(pv && sent>=72),.ring_word(sent<288?peer[sent]:65'd0),
        .ring_tag(tag),.local_valid(pv),.local_word(word),.local_tag(tag),
        .out_word(ring_out),.out_valid(rv),.out_tag(returned),.mismatch(mismatch));
    integer received=0;
    always @(posedge slow_clk) if (rst_n) begin
        if(pfault!==0) begin
            $display("REJECT,%0d,%0d",burst,$time);
            $finish;
        end
        prev<=|fv;
        if(inject && ((|fv) || pv || rv)) $fatal(1,"rejected data escaped");
        if(capture) begin
            if(approved < (burst+1)*3) $fatal(1,"early release");
            if (burst>=4) $fatal(1,"extra burst");
            $display("CAPTURE,%0d,%0d,%0d,%0d,%0d",burst,t0[burst],end_wire[burst],$time,dwell);
            burst<=burst+1;
        end
        if(pv) begin
            if(word!==expected[sent] || pl!==(sent%72==71)) $fatal(1,"pack %d",sent);
            if(sent%72==0 || pl) $display("RING,%0d,%0d,%0d",sent/72,sent%72,$time);
            sent<=sent+1;
        end
        if(mismatch!==0) $fatal(1,"tag");
        if(rv) begin
            if(returned!==received/72 || ring_out!==merged[received]) $fatal(1,"merge %d",received);
            if(received%72==0 || received%72==71)
                $display("NEXT,%0d,%0d,%0d",received/72,received%72,$time);
            received<=received+1;
        end
    end

    integer j,w0,w1,w2,w3;
    initial begin
        if(!$value$plusargs("mode=%s",mode)||!$value$plusargs("phase=%d",phase)||
           !$value$plusargs("period=%d",period)||!$value$plusargs("w0=%d",w0)||
           !$value$plusargs("w1=%d",w1)||!$value$plusargs("w2=%d",w2)||
           !$value$plusargs("w3=%d",w3)) $fatal(1,"arguments");
        waits[0]=w0; waits[1]=w1; waits[2]=w2; waits[3]=w3;
        if(!$value$plusargs("inject=%d",inject)) inject=0;
        $readmemh({mode,".wire"},rom);
        $readmemh({mode,".mask"},masks);
        $readmemh("shared.act",act);
        $readmemh("packed.mem",memory);
        $readmemh({mode,".gold"},expected);
        $readmemh({mode,".peer"},peer);
        $readmemh({mode,".sum"},merged);
        for(j=0;j<3;j=j+1) ap[j]=0;
        repeat(12+phase) @(negedge clk);
        #100; rst_n=1;
        if(inject) begin
            repeat(380) @(negedge slow_clk);
            if(!failed || !rx_error || approved!=inject-1 || ptr!=411 || sent || received || burst)
                $fatal(1,"fault containment");
            $display("BLOCKED,%0d,%0d,%0d",inject,sent,received);
            $finish;
        end
        repeat(1100) @(negedge slow_clk);
        if(launched!=4 || ptr!=1644 || approved!=12 || req!=384 || burst!=4 || sent!=288 || received!=288
           || ap[0]!=512 || ap[1]!=512 || ap[2]!=512 || busy!==0) $fatal(1,"count");
        $display("PASS,%s,%0d,%0d,%0d",mode,phase,period,received);
        $finish;
    end
endmodule
