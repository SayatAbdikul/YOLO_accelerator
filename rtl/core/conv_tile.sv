//============================================================================
// conv_tile.sv — Phase-2 compute-core capstone: the conv output pipeline.
//
//   mac_array (16xN systolic GEMM)  ->  per-output-channel requantize  ->
//   activation LUT  ->  INT8 codes
//
// One single-pass tile: the reduction (Cin·K²) fits one 16-deep array pass, so
// the array's column sums ARE the conv accumulator output. (Multi-pass
// accumulation over k-taps × ic-tiles via the ABUF banks is Phase-3 dataflow.)
// Bit-exact vs argus.ops.apply_lut(requantize_per_channel(conv2d_int8(...))).
//
// Each output channel j has its own requant params (bias/M0/n); the activation
// table is per-tensor (the same LUT broadcast-loaded into every lane).
//============================================================================
module conv_tile
  import argus_pkg::*;
#(
  parameter int N = ARRAY_N,
  parameter int K = ARRAY_K
)(
  input  logic                  clk,
  input  logic                  rst_n,
  // array weight tile
  input  logic                  w_load,
  input  logic [N*K*W_W-1:0]    w_bus,
  // per-output-channel requant params + shared output zero-point
  input  logic [N*BIAS_W-1:0]   bias_bus,
  input  logic [N*MANT_W-1:0]   mant_bus,
  input  logic [N*N_W-1:0]      n_bus,
  input  logic signed [31:0]    z_out,
  // activation LUT load (broadcast to all lanes)
  input  logic                  lut_load,
  input  logic [7:0]            lut_addr,
  input  logic signed [7:0]     lut_data,
  // activation stream
  input  logic                  en,
  input  logic                  in_valid,
  input  logic [K*ACT_W-1:0]    a_vec,
  // result: INT8 code per output channel, valid with out_valid
  output logic                  out_valid,
  output logic [N*ACT_W-1:0]    y_codes
);
  localparam int LC = ACC_W;
  localparam int LB = BIAS_W;
  localparam int LM = MANT_W;
  localparam int LN = N_W;
  localparam int LA = ACT_W;

  wire [N*ACC_W-1:0] y_vec;

  mac_array #(.N(N), .K(K)) u_arr (
    .clk(clk), .rst_n(rst_n), .w_load(w_load), .w_bus(w_bus),
    .en(en), .in_valid(in_valid), .a_vec(a_vec),
    .out_valid(out_valid), .y_vec(y_vec)
  );

  genvar j;
  generate
    for (j = 0; j < N; j = j + 1) begin : lane
      wire signed [7:0] rq_j;
      wire              ovf_j;
      requantize u_rq (
        .acc  ($signed(y_vec[j*LC +: LC])),
        .bias ($signed(bias_bus[j*LB +: LB])),
        .mant ($signed(mant_bus[j*LM +: LM])),
        .n    (n_bus[j*LN +: LN]),
        .z_out(z_out),
        .q_out(rq_j),
        .ovf  (ovf_j)
      );
      act_lut u_lut (
        .clk(clk), .load_en(lut_load), .load_addr(lut_addr), .load_data(lut_data),
        .x(rq_j), .y(y_codes[j*LA +: LA])
      );
    end
  endgenerate
endmodule
