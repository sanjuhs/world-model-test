`timescale 1ps/1ps
module tb;
    reg tc=0,rc=0,rst_n=0,in_valid=0;
    reg [127:0] in_data=0,fault=0;
    wire [127:0] tx_data,wire_data,rx_data;
    wire in_ready,rx_valid,rx_start,rx_error;
    always #1000 tc=~tc;
    initial begin #1350; forever #1000 rc=~rc; end
    tx sender(.clk(tc), .*);
    frontend link(.clk(tc), .*);
    rx receiver(.clk(rc), .*);
    integer sent=0,checked=0,delivered=0,starts=0,errors=0,escapes=0;
    reg [127:0] expected [0:4999];
    reg [2:0] flags [0:4999];
    reg [127:0] data [0:679];
    reg [31:0] state;
    integer i,j,f,k,used,measure,begin_count,prior_esc;
    string mode,vcd;

    function automatic [127:0] tagged_word(input [127:0] d,input [15:0] code);
        integer n;
        begin
            tagged_word=d;
            for(n=0;n<16;n=n+1) tagged_word[4*n]=code[n];
        end
    endfunction
    function automatic collision(input [127:0] d);
        begin collision = (tagged_word(d,16'hb294) & ~128'h11) == (d & ~128'h11); end
    endfunction
    task advance;
        begin
            state=state^(state<<13); state=state^(state>>17); state=state^(state<<5);
        end
    endtask
    task vectors;
        reg [127:0] last;
        integer n,l;
        begin
            state=32'h2345fe11; last=0;
            for(n=0;n<680;n=n+1) begin
                data[n]=0;
                if(n%17==0) begin
                    for(l=0;l<8;l=l+1) begin
                        advance();
                        data[n][16*l +: 16]=16'h2800 | state[9:0];
                    end
                end else begin
                    for(l=0;l<32;l=l+1) begin
                        advance();
                        if(mode=="random") data[n][4*l +: 4]=state[3:0];
                        else if(state[1:0]==0) data[n][4*l +: 4]=last[4*l +: 4];
                        else data[n][4*l +: 4]={2'b0,state[3:2]}-{2'b0,state[5:4]};
                    end
                    last=data[n];
                end
            end
        end
    endtask

    // A new beat begins one cycle after the preceding beat. Compare every
    // launched bit independently of the decoder, including control symbols.
    task tick(input v,input [127:0] d,input take,input [127:0] line,
              input [127:0] corrupt,input [2:0] decoded);
        begin
            @(negedge tc);
            in_valid=v; in_data=d; fault=corrupt;
            @(posedge tc);
            if(v && in_ready!==take) $fatal(1,"Ready mismatch %0d",sent);
            expected[sent]=d; flags[sent]=decoded;
            sent=sent+1;
            #10;
            if(tx_data!==line) $fatal(1,"TX beat %0d got %h expected %h",sent-1,tx_data,line);
        end
    endtask
    always @(posedge rc) begin
        #20;
        if ($time>=14370 && checked<sent) begin
            if({rx_error,rx_start,rx_valid}!==flags[checked])
                $fatal(1,"RX control %0d got %b expected %b",checked,{rx_error,rx_start,rx_valid},flags[checked]);
            if(rx_valid && rx_data!==expected[checked])
                $fatal(1,"RX data %0d got %h expected %h",checked,rx_data,expected[checked]);
            delivered=delivered+rx_valid; starts=starts+rx_start; errors=errors+rx_error;
            checked=checked+1;
        end
    end
    task idle;
        begin tick(0,0,0,0,0,0); end
    endtask
    task comma(input [127:0] d);
        begin tick(1,d,0,tagged_word(0,16'hb294),0,0); end
    endtask
    task send(input [127:0] d,input first);
        begin
            if(collision(d)) begin
                tick(1,d,0,tagged_word(0,16'hb295),0,0);
                escapes=escapes+1;
                tick(1,d,1,d^128'h100,0,{1'b0,first,1'b1});
            end else tick(1,d,1,d,0,{1'b0,first,1'b1});
        end
    endtask
    task replay;
        integer n,base;
        begin
            base=sent;
            for(n=0;n<680;n=n+1) begin
                if(n%136==0) comma(data[n]);
                send(data[n],n%136==0);
            end
            if(used==1) while(sent-base<2048) idle();
        end
    endtask
    task stress;
        reg [127:0] d,cmd,bad;
        integer n;
        begin
            // Every possible reserved low tag, also all zero, all one and A5.
            cmd=tagged_word(0,16'hb294); bad=tagged_word(0,16'hb295);
            comma(cmd);
            for(n=0;n<136;n=n+1) send(tagged_word({16{8'ha5}},16'hb294+(n%4)),n==0);
            comma(0); send(0,1); send(~128'b0,0); send({16{8'ha5}},0);
            tick(0,0,0,tagged_word(0,16'hb296),0,3'b100); idle();
            // Damage the comma. Drop this entire unacquired frame.
            tick(1,0,0,cmd,128'h100,0);
            for(n=0;n<136;n=n+1) tick(1,n,1,n,0,0);
            // Corrupt a second beat after an escape. Reject until next comma.
            comma(cmd);
            tick(1,cmd,0,bad,0,0);
            tick(1,cmd,1,cmd^128'h100,128'h10000,3'b100);
            for(n=1;n<136;n=n+1) tick(1,n,1,n,0,0);
            // Unexpected comma replaces the last beat. Next comma re-arms
            // acquisition and flags the truncated frame again.
            comma(0);
            for(n=0;n<135;n=n+1) send(n,n==0);
            tick(1,0,1,0,cmd,3'b100);
            tick(1,0,0,cmd,0,3'b100);
            for(n=0;n<136;n=n+1) send(n,n==0);
            idle();
        end
    endtask
    initial begin
        if(!$value$plusargs("mode=%s",mode)) mode="stress";
        if(!$value$plusargs("target=%d",used)) used=0;
        repeat(5) @(posedge tc);
        #100; rst_n=1;
        if(mode=="stress") stress();
        else begin
            vectors();
            replay();
            begin_count=sent; prior_esc=escapes;
            if($value$plusargs("vcd=%s",vcd)) begin
                $dumpfile(vcd); $dumpvars(0,sender,receiver);
            end
            replay();
            measure=sent-begin_count;
            if(measure!=(used==1 ? 2048 : 685+escapes-prior_esc)) $fatal(1,"Cycle count");
            $display("WINDOW mode=%s target=%0d cycles=%0d payload_bits=87040 escapes=%0d",
                     mode,used,measure,escapes-prior_esc);
        end
        repeat(3) @(posedge rc);
        #100;
        if(sent!=checked) $fatal(1,"Missing RX checks");
        if(mode=="stress") begin
            if(delivered!=410 || errors!=4 || starts!=4 || escapes!=136) $fatal(1,"Fault counts");
        end else if(delivered!=1360 || starts!=10 || errors) $fatal(1,"Replay counts");
        $display("PASS mode=%s target=%0d checked=%0d valid=%0d starts=%0d errors=%0d escapes=%0d",
                 mode,used,checked,delivered,starts,errors,escapes);
        $finish;
    end
endmodule
