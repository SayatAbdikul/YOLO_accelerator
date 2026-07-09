//============================================================================
// mac_array.sv — 16xN weight-stationary systolic INT8 MAC array (doc 02 §2-3).
//
// Tiled GEMM:  out[n][p] = SUM_k w[k][n] * a[k][p]
//   k = reduction term  (row,    0..K-1)
//   n = output channel  (column, 0..N-1)
//   p = streamed spatial position (one activation column-vector per cycle)
//
// Weights are loaded stationary (w_load, parallel from WBUF). Activation row k
// is skewed in by k cycles; partial sums accumulate DOWN each column; column
// outputs are deskewed at the bottom (column j delayed N-1-j) so one full
// output-channel vector emerges per streamed position, L = K+N-1 cycles after
// it enters. in_valid is delayed by the same L to produce out_valid, so the
// consumer never needs to know the latency.
//
// Verified bit-exact against argus.ops.conv2d_int8 (GEMM form) in tb_mac_array.
//============================================================================
module mac_array
  import argus_pkg::*;
#(
  parameter int N = ARRAY_N,                 // columns = output channels
  parameter int K = ARRAY_K                  // rows = reduction terms
)(
  input  logic                  clk,
  input  logic                  rst_n,
  input  logic                  w_load,      // latch the stationary weight tile
  input  logic [N*K*W_W-1:0]    w_bus,        // w[(i*N+j)] = row i, col j
  input  logic                  en,           // advance the pipeline
  input  logic                  in_valid,     // a_vec is a real position
  input  logic [K*ACT_W-1:0]    a_vec,        // a_vec[i] = a[row i][p]
  output logic                  out_valid,
  output logic [N*ACC_W-1:0]    y_vec         // y_vec[j] = out[col j][p]
);
  localparam int LW = W_W;
  localparam int LA = ACT_W;
  localparam int LC = ACC_W;
  localparam int L  = K + N - 1;             // input -> output latency

  integer ii, dd;
  genvar  i, j;

  // ---- unpack activation row vector --------------------------------------
  wire signed [ACT_W-1:0] arow [0:K-1];
  generate
    for (i = 0; i < K; i = i + 1) begin : g_arow
      assign arow[i] = $signed(a_vec[i*LA +: LA]);
    end
  endgenerate

  // ---- input skew: row i delayed i cycles (uniform K-deep SR, tap i-1) ----
  logic signed [ACT_W-1:0] sr [0:K-1][0:K-1];
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (ii = 0; ii < K; ii = ii + 1)
        for (dd = 0; dd < K; dd = dd + 1) sr[ii][dd] <= '0;
    end else if (en) begin
      for (ii = 0; ii < K; ii = ii + 1) begin
        sr[ii][0] <= arow[ii];
        for (dd = 1; dd < K; dd = dd + 1) sr[ii][dd] <= sr[ii][dd-1];
      end
    end
  end
  wire signed [ACT_W-1:0] askew [0:K-1];
  generate
    for (i = 0; i < K; i = i + 1) begin : g_skew
      if (i == 0) assign askew[0] = arow[0];
      else        assign askew[i] = sr[i][i-1];
    end
  endgenerate

  // ---- PE grid -----------------------------------------------------------
  wire signed [ACT_W-1:0] a_h  [0:K-1][0:N-1];   // activation flows right
  wire signed [ACC_W-1:0] ps_v [0:K-1][0:N-1];   // partial sum flows down
  generate
    for (i = 0; i < K; i = i + 1) begin : grow
      for (j = 0; j < N; j = j + 1) begin : gcol
        wire signed [LA-1:0] a_in_ij;
        wire signed [LC-1:0] psum_in_ij;
        if (j == 0) assign a_in_ij = askew[i];
        else        assign a_in_ij = a_h[i][j-1];
        if (i == 0) assign psum_in_ij = 32'sd0;
        else        assign psum_in_ij = ps_v[i-1][j];
        pe u_pe (
          .clk(clk), .rst_n(rst_n), .en(en), .w_load(w_load),
          .w_in    ($signed(w_bus[(i*N + j)*LW +: LW])),
          .a_in    (a_in_ij),
          .psum_in (psum_in_ij),
          .a_out   (a_h[i][j]),
          .psum_out(ps_v[i][j])
        );
      end
    end
  endgenerate
  wire signed [ACC_W-1:0] col_sum [0:N-1];
  generate
    for (j = 0; j < N; j = j + 1) begin : g_colsum
      assign col_sum[j] = ps_v[K-1][j];
    end
  endgenerate

  // ---- output deskew: col j delayed (N-1-j) cycles -----------------------
  logic signed [ACC_W-1:0] dsr [0:N-1][0:N-1];
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (ii = 0; ii < N; ii = ii + 1)
        for (dd = 0; dd < N; dd = dd + 1) dsr[ii][dd] <= '0;
    end else if (en) begin
      for (ii = 0; ii < N; ii = ii + 1) begin
        dsr[ii][0] <= col_sum[ii];
        for (dd = 1; dd < N; dd = dd + 1) dsr[ii][dd] <= dsr[ii][dd-1];
      end
    end
  end
  generate
    for (j = 0; j < N; j = j + 1) begin : g_y
      if (N-1-j == 0) assign y_vec[j*LC +: LC] = col_sum[j];
      else            assign y_vec[j*LC +: LC] = dsr[j][(N-1-j)-1];
    end
  endgenerate

  // ---- valid pipeline: in_valid delayed by L -----------------------------
  logic [L-1:0] vsr;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n)  vsr <= '0;
    else if (en) vsr <= {vsr[L-2:0], in_valid};
  end
  assign out_valid = vsr[L-1];
endmodule
