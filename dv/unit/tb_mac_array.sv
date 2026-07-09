//============================================================================
// tb_mac_array.sv — stream a tiled GEMM through the 16x16 systolic array and
// check every output-channel vector bit-exact against numpy (W^T @ A) exported
// by dv/export_vectors.py. The array's out_valid flags each valid y_vec, so the
// test is robust to the exact pipeline latency (and verifies it: a wrong L
// misaligns out_valid and fails). Run from repo root.
//============================================================================
module tb_mac_array import argus_pkg::*; ();
  localparam int N = 16;
  localparam int K = 16;
  localparam int MAXP = 256;

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  logic               w_load, en, in_valid, out_valid;
  logic [N*K*W_W-1:0] w_bus;
  logic [K*ACT_W-1:0] a_vec;
  logic [N*ACC_W-1:0] y_vec;

  mac_array #(.N(N), .K(K)) dut (
    .clk(clk), .rst_n(rst_n), .w_load(w_load), .w_bus(w_bus),
    .en(en), .in_valid(in_valid), .a_vec(a_vec),
    .out_valid(out_valid), .y_vec(y_vec));

  logic [31:0] counts [0:7];
  logic [31:0] ma_w [0:N*K-1];
  logic [31:0] ma_a [0:MAXP*K-1];
  logic [31:0] ma_y [0:MAXP*N-1];
  int P, errors, cyc, p_in, p_out, k, n;
  logic signed [ACC_W-1:0] got, exp;

  initial begin
    errors = 0; w_load = 0; en = 0; in_valid = 0; w_bus = 0; a_vec = 0;
    $readmemh("dv/unit/vectors/counts.hex", counts);
    P = counts[6];
    $readmemh("dv/unit/vectors/ma_w.hex", ma_w);
    $readmemh("dv/unit/vectors/ma_a.hex", ma_a);
    $readmemh("dv/unit/vectors/ma_y.hex", ma_y);

    // reset
    rst_n = 0;
    @(negedge clk); @(negedge clk);
    rst_n = 1;

    // parallel-load the stationary weight tile: w_bus[(k*N+n)] = W[k][n]
    for (k = 0; k < K; k = k + 1)
      for (n = 0; n < N; n = n + 1)
        w_bus[(k*N + n)*W_W +: W_W] = ma_w[k*N + n][W_W-1:0];
    w_load = 1; en = 0;
    @(negedge clk);
    w_load = 0;

    // stream P positions; hold en through the drain; capture every out_valid
    en = 1; p_in = 0; p_out = 0;
    for (cyc = 0; cyc < P + (K + N - 1) + 8; cyc = cyc + 1) begin
      // sample outputs latched at the previous posedge
      if (out_valid) begin
        if (p_out < P) begin
          for (n = 0; n < N; n = n + 1) begin
            got = $signed(y_vec[n*ACC_W +: ACC_W]);
            exp = $signed(ma_y[p_out*N + n]);
            if (got !== exp) begin
              errors = errors + 1;
              if (errors <= 8) $display("  ARR p=%0d n=%0d got=%0d exp=%0d", p_out, n, got, exp);
            end
          end
        end
        p_out = p_out + 1;
      end
      // drive next position
      if (p_in < P) begin
        for (k = 0; k < K; k = k + 1)
          a_vec[k*ACT_W +: ACT_W] = ma_a[p_in*K + k][ACT_W-1:0];
        in_valid = 1;
        p_in = p_in + 1;
      end else begin
        in_valid = 0;
      end
      @(negedge clk);
    end

    if (p_out != P) begin
      errors = errors + 1;
      $display("  ARR valid-count mismatch: got %0d out_valid, expected %0d", p_out, P);
    end

    if (errors == 0) $display("TB tb_mac_array: PASS (%0d positions x %0dx%0d GEMM)", P, K, N);
    else             $display("TB tb_mac_array: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
