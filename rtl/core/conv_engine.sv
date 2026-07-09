//============================================================================
// conv_engine.sv — Phase-3 multi-pass convolution datapath (doc 02 §3.1).
//
// Generalizes conv_tile (single 16-deep pass) to real convolutions whose
// reduction Cin·K² needs NPASS = K² · ceil(Cin/16) weight-stationary passes:
//
//     mac_array (16xN GEMM)  ─colsum/pos─▶  ABUF (INT32 accumulate over passes)
//                                              │ drain (1 pos/cycle)
//                                              ▼
//                            per-channel requantize ─▶ act_lut ─▶ INT8 codes
//
// Control split (the descriptor sequencer of Phase 4 will drive these; the TB
// stands in for it now):
//   • Per pass: load the 16x16 weight tile (w_load), pulse pass_start (resets
//     the output-position counter, latches first_pass), then stream P activation
//     columns (en/in_valid/a_vec) and hold en for L=K+N-1 more cycles so the
//     array's pipeline drains — every out_valid column-sum is accumulated into
//     ABUF[pos]. first_pass=1 on pass 0 clears ABUF; later passes add.
//     Passes do NOT overlap: a pass fully drains before the next loads weights,
//     so the stationary-weight swap never corrupts in-flight outputs. (Weight
//     double-buffering to hide the L-cycle bubble is a later optimization.)
//   • After the last pass: pulse drain_go with n_pos=P. The engine walks ABUF
//     positions 0..P-1, each cycle emitting one position's N requantized +
//     activated INT8 codes with drain_valid.
//
// Bit-exact vs apply_lut(requantize_per_channel(conv2d_int8(...))) for Cin>16,
// K>1 — the accumulated ABUF value equals conv2d_int8's INT32 output exactly
// (summing the per-pass partial GEMMs partitions the same reduction).
//============================================================================
module conv_engine
  import argus_pkg::*;
#(
  parameter int N    = ARRAY_N,          // output channels (array columns)
  parameter int K    = ARRAY_K,          // reduction terms per pass (array rows)
  parameter int PMAX = 128,              // max output-tile positions (ABUF depth)
  parameter int AW   = $clog2(PMAX),     // position-address width
  parameter int CW   = $clog2(PMAX+1)    // position-count width (0..PMAX)
)(
  input  logic                  clk,
  input  logic                  rst_n,
  // ---- pass control ----
  input  logic                  pass_start,   // pulse: reset out_cnt, latch first
  input  logic                  first_pass,   // 1 => this pass clears ABUF
  // ---- array weight tile (loaded per pass) ----
  input  logic                  w_load,
  input  logic [N*K*W_W-1:0]    w_bus,
  // ---- activation stream (driven per pass) ----
  input  logic                  en,
  input  logic                  in_valid,
  input  logic [K*ACT_W-1:0]    a_vec,
  // ---- per-output-channel requant params + shared output zero-point ----
  input  logic [N*BIAS_W-1:0]   bias_bus,
  input  logic [N*MANT_W-1:0]   mant_bus,
  input  logic [N*N_W-1:0]      n_bus,
  input  logic signed [31:0]    z_out,
  // ---- activation LUT load (broadcast to all lanes) ----
  input  logic                  lut_load,
  input  logic [7:0]            lut_addr,
  input  logic signed [7:0]     lut_data,
  // ---- drain ----
  input  logic                  drain_go,     // pulse: start draining n_pos positions
  input  logic [CW-1:0]         n_pos,        // positions to drain (<= PMAX)
  output logic                  drain_valid,  // high while emitting a position
  output logic [AW-1:0]         drain_pos,    // position index being emitted
  output logic [N*ACT_W-1:0]    y_codes
);
  localparam int LC = ACC_W;
  localparam int LB = BIAS_W;
  localparam int LM = MANT_W;
  localparam int LN = N_W;
  localparam int LA = ACT_W;

  // ---- 16xN systolic array (one pass's partial GEMM) ----------------------
  wire                arr_out_valid;
  wire [N*ACC_W-1:0]  arr_y_vec;
  mac_array #(.N(N), .K(K)) u_arr (
    .clk(clk), .rst_n(rst_n), .w_load(w_load), .w_bus(w_bus),
    .en(en), .in_valid(in_valid), .a_vec(a_vec),
    .out_valid(arr_out_valid), .y_vec(arr_y_vec)
  );

  // ---- drain sequencer ----------------------------------------------------
  logic           draining;
  logic [CW-1:0]  dc;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      draining <= 1'b0;
      dc       <= '0;
    end else if (drain_go) begin
      draining <= 1'b1;
      dc       <= '0;
    end else if (draining) begin
      if (dc == n_pos - 1) draining <= 1'b0;   // last position emitted this cycle
      dc <= dc + 1'b1;
    end
  end
  assign drain_valid = draining;
  assign drain_pos   = dc[AW-1:0];

  // ---- output-position counter (accumulate side, follows the array stream) -
  logic [CW-1:0] out_cnt;
  logic          first_q;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      out_cnt <= '0;
      first_q <= 1'b0;
    end else if (pass_start) begin
      out_cnt <= '0;
      first_q <= first_pass;
    end else if (arr_out_valid) begin
      out_cnt <= out_cnt + 1'b1;
    end
  end

  // ---- ABUF: accumulate each pass's column-sums; read for drain -----------
  wire [N*ACC_W-1:0] abuf_dout;
  abuf #(.NLANES(N), .PMAX(PMAX)) u_abuf (
    .clk(clk), .rst_n(rst_n),
    .acc_en  (arr_out_valid & ~draining),
    .acc_first(first_q),
    .acc_addr(out_cnt[AW-1:0]),
    .din_vec (arr_y_vec),
    .rd_addr (dc[AW-1:0]),
    .dout_vec(abuf_dout)
  );

  // ---- drain datapath: per-channel requantize -> activation LUT -----------
  // ABUF read, requantize and LUT are all combinational, so y_codes is valid
  // the same cycle dc selects a position (drain_valid is the registered gate).
  genvar j;
  generate
    for (j = 0; j < N; j = j + 1) begin : lane
      wire signed [7:0] rq_j;
      wire              ovf_j;
      requantize u_rq (
        .acc  ($signed(abuf_dout[j*LC +: LC])),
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
