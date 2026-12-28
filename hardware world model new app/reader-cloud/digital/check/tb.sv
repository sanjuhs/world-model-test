`timescale 1ps/1ps
// The checker is placed separately. To isolate its activity the surrounding
// framing logic uses the 137-beat variant at RTL with ideal parallel loopback.
module tb;
    reg clk=0,rst_n=0,in_valid=0;
    always #1000 clk=~clk;
    reg [127:0] in_data=0,mask=0,delayed=0;
    wire in_ready,rx_start,rx_error,rx_valid,commit,reject,payload_valid;
    wire [127:0] tx_data,rx_data;
    wire [127:0] wire_data=tx_data^delayed;
    always @(posedge clk) delayed<=mask;
    tx sender(.*);
    rx receiver(.*);
    integrity dut(.*);

    integer n,l,s,target,slots=0,accepts=0,drops=0,words=0,base=0;
    reg [127:0] data [0:136];
    reg [31:0] random;
    string mode,vcd;
    task generate_body(input integer fault);
        integer j,k;
        begin
            data[136]=0;
            for(j=0;j<136;j=j+1) begin
                data[j]=0;
                for(k=0;k<32;k=k+1) begin
                    random=random^(random<<13); random=random^(random>>17); random=random^(random<<5);
                    if(mode=="quantized") data[j][4*k+:4]={2'b0,random[1:0]}-{2'b0,random[3:2]};
                    else data[j][4*k+:4]=random[3:0];
                end
                if(j%17==0) data[j]={8{16'h2a13}};
                data[136]=data[136]^data[j];
            end
            if(fault==5) begin
                // Force the parity trailer to have exactly the escape tag.
                for(k=0;k<16;k=k+1) begin
                    data[135][4*k]=data[135][4*k]^data[136][4*k]^((16'hb295>>k)&1);
                    data[136][4*k]=(16'hb295>>k)&1;
                end
            end
        end
    endtask
    task frame(input integer fault);
        integer j;
        begin
            generate_body(fault);
            for(j=0;j<=136;j=j+1) begin
                @(negedge clk); in_valid=1; in_data=data[j]; mask=0; #200;
                while(!in_ready) begin
                    slots=slots+1; @(negedge clk); #200;
                end
                if((fault==1 || fault==3 || fault==4) && j==9) mask[100]=1;
                if(fault==2 && j==136) mask[99]=1;
                if(fault==3 && j==17) mask[100]=1;
                if(fault==4 && j==17) mask[101]=1;
                slots=slots+1;
            end
        end
    endtask
    task idle;
        begin @(negedge clk); in_valid=0; in_data=0; mask=0; slots=slots+1; #200; end
    endtask
    task burst;
        integer start_pos,m;
        begin
            random=32'h41f710d7;
            start_pos=slots;
            for(m=0;m<5;m=m+1) frame(0);
            if(target) while(slots-start_pos<2048) idle();
        end
    endtask
    always @(posedge clk) begin
        if (rst_n) begin
            if (payload_valid) words=words+1;
            if(commit) accepts=accepts+1;
            if(reject) drops=drops+1;
            if(commit && reject) $fatal(1,"Ambiguous decision");
            if(rx_error) $fatal(1,"Unexpected structural framing error");
        end
    end
    initial begin
        if(!$value$plusargs("mode=%s",mode)) mode="faults";
        if(!$value$plusargs("target=%d",target)) target=0;
        repeat(5) @(posedge clk);
        #100; rst_n=1;
        if(mode=="faults") begin
            random=32'h4f6ed431;
            for(s=0;s<6;s=s+1) begin
                base=slots; frame(s);
                if(s==5 && slots-base<139) $fatal(1,"Trailer escape missing");
                repeat(6) idle();
                if(words!=136*(s+1)) $fatal(1,"Trailer leaked to consumer");
                if(accepts+drops!=s+1) $fatal(1,"Missing frame decision");
                if(drops!=((s>=1)+(s>=2)+(s>=4))) $fatal(1,"Incorrect decision %0d",s);
                $display("CASE %0d cumulative_accept=%0d cumulative_reject=%0d",s,accepts,drops);
            end
        end else begin
            burst(); base=slots;
            if($value$plusargs("vcd=%s",vcd)) begin $dumpfile(vcd); $dumpvars(0,dut); end
            burst();
            $display("WINDOW mode=%s target=%0d cycles=%0d",mode,target,slots-base);
            repeat(6) idle();
            if(accepts!=10 || drops!=0 || words!=1360) $fatal(1,"Replay mismatch");
        end
        $display("PASS mode=%s target=%0d accept=%0d reject=%0d payload=%0d",mode,target,accepts,drops,words);
        $finish;
    end
endmodule
