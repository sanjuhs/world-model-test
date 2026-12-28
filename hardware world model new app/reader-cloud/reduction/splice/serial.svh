// Existing 4:1 behavioral link. The receiver's first sampling edge
// is 3.350 ns after TX launch. Slow RX clock stays +1 ns modulo 2.
reg rc=0;
initial begin #1350; forever #1000 rc=~rc; end
wire [127:0] fault=(inject!=0 && in_ready && ptr==137*inject-1) ? 128'd1<<99 : 0;
wire [127:0] wire_data,raw_data;
wire raw_valid,raw_start,raw_error;
wire [383:0] raw_staged;
wire [2:0] raw_lanes,raw_first;
wire raw_abort;
integer data_ps=1050, control_ps=1050, stage_ps=1500;
initial begin
    if(!$value$plusargs("data=%d",data_ps)) data_ps=1050;
    if(!$value$plusargs("control=%d",control_ps)) control_ps=1050;
    if(!$value$plusargs("stage=%d",stage_ps)) stage_ps=1500;
end
frontend link(.clk(clk),.tx_data(tx_data),.fault(fault),.wire_data(wire_data));
rx endpoint(.clk(rc),.rx_data(raw_data),.rx_valid(raw_valid),
    .rx_start(raw_start),.rx_error(raw_error),.*);
// Fixed inertial testbench delays model arrival envelopes, not cell timing.
assign #(data_ps) rx_data=raw_data;
assign #(control_ps) {rx_valid,rx_start,rx_error}={raw_valid,raw_start,raw_error};
bridge crossing(.clk(rc),.staged(raw_staged),.valid(raw_lanes),
    .start(raw_first),.abort(raw_abort),.*);
assign #(stage_ps) {staged,valid,start,abort}={raw_staged,raw_lanes,raw_first,raw_abort};

// Independent stage-level comparison catches even a single stale data cycle.
integer checked[0:2],k0;
reg [127:0] original[0:1631];
initial for(k0=0;k0<3;k0=k0+1) checked[k0]=0;
always @(posedge slow_clk) if(rst_n && !inject) begin
    for(k0=0;k0<3;k0=k0+1) if(valid[k0]) begin
        if(start[k0]!==(checked[k0]%136==0) ||
           staged[128*k0+:128]!==original[3*checked[k0]+k0])
            $fatal(1,"staged mismatch lane=%0d beat=%0d time=%0d",k0,checked[k0],$time);
        checked[k0]=checked[k0]+1;
    end
end
