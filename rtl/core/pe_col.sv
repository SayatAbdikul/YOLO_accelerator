//============================================================================
// pe_col.sv — one column of K weight-stationary PEs with chained partial sums
// (one output channel's reduction). psum enters the top at 0 and accumulates
// down to psum_bot. This is column 0 of the full array (no horizontal skew);
// it isolates and verifies the descending-psum dot-product datapath.
//
// Packed-bus ports (row i occupies bits [i*W +: W]) for iverilog portability.
//============================================================================
module pe_col
  import argus_pkg::*;
#(
  parameter int K = ARRAY_K
)(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    en,
  input  logic                    w_load,
  input  logic [K*W_W-1:0]        w_bus,    // row i weight     = w_bus[i*W_W +: W_W]
  input  logic [K*ACT_W-1:0]      a_bus,    // row i activation = a_bus[i*ACT_W +: ACT_W]
  output logic signed [ACC_W-1:0] psum_bot
);
  // Local copies so the indexed part-select widths are unambiguously constant
  // (iverilog won't treat a package localparam as constant inside generate).
  localparam int LW = W_W;
  localparam int LA = ACT_W;

  wire signed [ACT_W-1:0] a_nc  [0:K-1];     // a_out unused in a single column
  wire signed [ACC_W-1:0] psum  [0:K];       // psum[0]=top(0) .. psum[K]=bottom
  assign psum[0] = 32'sd0;

  genvar i;
  generate
    for (i = 0; i < K; i = i + 1) begin : row
      pe u_pe (
        .clk(clk), .rst_n(rst_n), .en(en), .w_load(w_load),
        .w_in   ($signed(w_bus[i*LW +: LW])),
        .a_in   ($signed(a_bus[i*LA +: LA])),
        .psum_in(psum[i]),
        .a_out  (a_nc[i]),
        .psum_out(psum[i+1])
      );
    end
  endgenerate

  assign psum_bot = psum[K];
endmodule
