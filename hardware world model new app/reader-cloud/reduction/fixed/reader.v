// One start comma + 136 pre-masked payloads + one pre-masked XOR trailer.
// On the first in_valid cycle only in_mask is consumed. Keep the first
// in_data stable until in_ready, then deliver a word on each following edge.
module tx(input clk, rst_n, in_valid, input [127:0] in_data,
          input [7:0] in_mask, output in_ready, output reg [127:0] tx_data);
    reg body;
    reg [7:0] index;
    wire [15:0] symbol = {14'h2ca5, !in_valid, 1'b0};
    reg [127:0] marker;
    integer i;
    always @* begin
        marker = 0;
        for(i=0;i<16;i=i+1) marker[4*i] = symbol[i];
        for(i=0;i<8;i=i+1) begin
            marker[64+4*i] = in_mask[i];
            marker[96+4*i] = !in_mask[i];
        end
    end
    assign in_ready = body;
    always @(posedge clk) begin
        tx_data <= !rst_n ? 128'd0 : body && in_valid ? in_data :
                   (body || in_valid) ? marker : 128'd0;
        if(!rst_n || !in_valid || (body && index==136)) begin
            body <= 0;
            index <= 0;
        end else if(!body) begin
            body <= 1;
            index <= 0;
        end else index <= index+1'b1;
    end
endmodule

// The first phase of each lane carries every control and mask bit.
// Capture later phases directly. Rolling parity sees registered data.
// All 136 outputs are speculative until commit. Any error poisons the
// stream until reset, including a malformed or interrupted frame.
module rx(input clk, rst_n, input [127:0] wire_data,
          output reg [127:0] rx_data, output reg rx_valid, rx_start, rx_error, commit);
    reg body, trailer, pending;
    reg [7:0] index, mask;
    reg [127:0] partial;
    wire [15:0] tag;
    wire [7:0] header, inverse;
    wire [127:0] decoded;
    genvar i;
    generate
        for(i=0;i<16;i=i+1) assign tag[i]=wire_data[4*i];
        for(i=0;i<8;i=i+1) begin
            assign header[i]=wire_data[64+4*i];
            assign inverse[i]=wire_data[96+4*i];
        end
        for(i=0;i<128;i=i+1) begin : unmask
            if(i>=8 && i<40 && i%4==0)
                assign decoded[i]=wire_data[i]^mask[(i-8)/4];
            else assign decoded[i]=wire_data[i];
        end
    endgenerate
    wire reserved = tag[15:2]==14'h2ca5;
    wire comma = reserved && tag[1:0]==0 && (header==~inverse);
    wire malformed = body ? reserved : (|tag && !comma);
    wire wrong = pending && (|partial);
    wire accept = body && !reserved && !rx_error;
    always @(posedge clk) begin
        rx_data <= decoded;
        if(rx_valid || trailer)
            partial <= rx_data ^ (rx_start ? 128'd0 : partial);
        if(!rst_n) begin
            rx_valid <= 0;
            rx_start <= 0;
            rx_error <= 0;
            commit <= 0;
            index <= 0;
            body <= 0;
            trailer <= 0;
            pending <= 0;
        end else begin
            rx_error <= rx_error || malformed || wrong;
            commit <= pending && !wrong && !rx_error;
            rx_valid <= accept && index!=136;
            rx_start <= accept && index==0;
            trailer <= accept && index==136;
            pending <= trailer;
            if(!body && comma) mask <= header;
            if(!body) begin
                body <= comma && !rx_error;
                index <= 0;
            end else begin
                index <= index+1'b1;
                if(index==136 || reserved || rx_error) body <= 0;
            end
        end
    end
endmodule
