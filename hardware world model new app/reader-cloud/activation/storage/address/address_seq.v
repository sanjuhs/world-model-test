// One packed activation SRAM address per accepted issue. The caller provides
// predecoded chunks of eight 64-column tiles. One chunk occupies 96 words.
// Launch when idle, with span in 1..28 and both first and stride below span.
// The descriptor is sampled only on start. A zero length completes at once.
module address_seq(
    input wire clk, rst_n, start, issue,
    input wire [4:0] first, span, stride,
    input wire [11:0] trios,
    output reg valid_address,
    output wire [3:0] bank,
    output wire [7:0] addr,
    output reg done
);
    reg [4:0] width, step, chunk, low;
    reg [6:0] page;
    reg [1:0] part;
    reg [11:0] left;
    assign bank = page[6:3];
    assign addr = {page[2:0],low};

    // Three pages per chunk. Plan the next chunk on leaving page zero,
    // a full 64 accepted reads before its address is needed.
    wire [5:0] advanced = {1'b0,chunk} + {1'b0,step};
    wire [5:0] wrapped = advanced - {1'b0,width};
    wire [4:0] next_chunk = wrapped[5] ? advanced[4:0] : wrapped[4:0];
    function [6:0] first_page;
        input [4:0] index;
        begin
            first_page = {2'b0,index} + {1'b0,index,1'b0};
        end
    endfunction

    always @(posedge clk) begin
        if (!rst_n) begin
            valid_address <= 0;
            done <= 0;
            page <= 0;
            low <= 0;
        end else begin
            done <= 0;
            if (!valid_address) begin
                if (start) begin
                    valid_address <= |trios;
                    done <= ~|trios;
                    width <= span;
                    step <= stride;
                    chunk <= first;
                    left <= trios;
                    part <= 0;
                    page <= first_page(first);
                    low <= 0;
                end
            end else if (issue) begin
                if (&low && part == 2 && left == 1) begin
                    // The final return and buffered vectors are still in flight.
                    valid_address <= 0;
                    done <= 1;
                end else begin
                    low <= low + 1'b1;
                    if (&low) begin
                        if (part == 0) chunk <= next_chunk;
                        if (part == 2) begin
                            page <= first_page(chunk);
                            part <= 0;
                            left <= left - 1'b1;
                        end else begin
                            page <= page + 1'b1;
                            part <= part + 1'b1;
                        end
                    end
                end
            end
        end
    end
endmodule
