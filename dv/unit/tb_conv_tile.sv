//============================================================================
// tb_conv_tile.sv — drive a 16->16 single-pass conv through the full compute
// pipeline (array -> per-channel requantize -> activation LUT) and check the
// final INT8 codes bit-exact against the chained oracle
//   apply_lut(requantize_per_channel(conv2d_int8(...)))
// exported by dv/export_vectors.py. Run from repo root.
//============================================================================
module tb_conv_tile import argus_pkg::*; ();
  localparam int N = 16;
  localparam int K = 16;
  localparam int MAXP = 256;

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  logic                w_load, lut_load, en, in_valid, out_valid;
  logic [N*K*W_W-1:0]  w_bus;
  logic [N*BIAS_W-1:0] bias_bus;
  logic [N*MANT_W-1:0] mant_bus;
  logic [N*N_W-1:0]    n_bus;
  logic signed [31:0]  z_out;
  logic [7:0]          lut_addr;
  logic signed [7:0]   lut_data;
  logic [K*ACT_W-1:0]  a_vec;
  logic [N*ACT_W-1:0]  y_codes;

  conv_tile #(.N(N), .K(K)) dut (
    .clk(clk), .rst_n(rst_n), .w_load(w_load), .w_bus(w_bus),
    .bias_bus(bias_bus), .mant_bus(mant_bus), .n_bus(n_bus), .z_out(z_out),
    .lut_load(lut_load), .lut_addr(lut_addr), .lut_data(lut_data),
    .en(en), .in_valid(in_valid), .a_vec(a_vec),
    .out_valid(out_valid), .y_codes(y_codes));

  logic [31:0] counts [0:15];
  logic [31:0] ctw [0:N*K-1], cta [0:MAXP*K-1], cty [0:MAXP*N-1];
  logic [31:0] cbias [0:N-1], cmant [0:N-1], cn [0:N-1], czout [0:0], lutv [0:255];
  int P, errors, cyc, p_in, p_out, k, n;
  logic signed [ACT_W-1:0] gotc, expc;

  initial begin
    errors = 0; w_load = 0; lut_load = 0; en = 0; in_valid = 0;
    w_bus = 0; a_vec = 0; bias_bus = 0; mant_bus = 0; n_bus = 0; z_out = 0;
    lut_addr = 0; lut_data = 0;
    $readmemh("dv/unit/vectors/counts.hex", counts); P = counts[10];
    $readmemh("dv/unit/vectors/ct_w.hex",    ctw);
    $readmemh("dv/unit/vectors/ct_a.hex",    cta);
    $readmemh("dv/unit/vectors/ct_y.hex",    cty);
    $readmemh("dv/unit/vectors/ct_bias.hex", cbias);
    $readmemh("dv/unit/vectors/ct_mant.hex", cmant);
    $readmemh("dv/unit/vectors/ct_n.hex",    cn);
    $readmemh("dv/unit/vectors/ct_zout.hex", czout);
    $readmemh("dv/unit/vectors/lut.hex",     lutv);

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1;

    // broadcast-load the activation table into every lane
    for (k = 0; k < 256; k = k + 1) begin
      @(negedge clk); lut_load = 1; lut_addr = k[7:0]; lut_data = $signed(lutv[k][7:0]);
    end
    @(negedge clk); lut_load = 0;

    // per-channel requant params + shared output zero-point (held stable)
    for (n = 0; n < N; n = n + 1) begin
      bias_bus[n*BIAS_W +: BIAS_W] = cbias[n];
      mant_bus[n*MANT_W +: MANT_W] = cmant[n];
      n_bus  [n*N_W    +: N_W]     = cn[n][N_W-1:0];
    end
    z_out = $signed(czout[0]);

    // load the array weight tile: w_bus[(ic*N+oc)] = W[ic][oc]
    for (k = 0; k < K; k = k + 1)
      for (n = 0; n < N; n = n + 1)
        w_bus[(k*N + n)*W_W +: W_W] = ctw[k*N + n][W_W-1:0];
    w_load = 1; en = 0; @(negedge clk); w_load = 0;

    // stream P positions, drain, capture each out_valid
    en = 1; p_in = 0; p_out = 0;
    for (cyc = 0; cyc < P + (K + N - 1) + 8; cyc = cyc + 1) begin
      if (out_valid) begin
        if (p_out < P)
          for (n = 0; n < N; n = n + 1) begin
            gotc = $signed(y_codes[n*ACT_W +: ACT_W]);
            expc = $signed(cty[p_out*N + n][ACT_W-1:0]);
            if (gotc !== expc) begin
              errors = errors + 1;
              if (errors <= 8) $display("  CT p=%0d oc=%0d got=%0d exp=%0d", p_out, n, gotc, expc);
            end
          end
        p_out = p_out + 1;
      end
      if (p_in < P) begin
        for (k = 0; k < K; k = k + 1)
          a_vec[k*ACT_W +: ACT_W] = cta[p_in*K + k][ACT_W-1:0];
        in_valid = 1; p_in = p_in + 1;
      end else in_valid = 0;
      @(negedge clk);
    end

    if (p_out != P) begin
      errors = errors + 1;
      $display("  CT valid-count mismatch: %0d != %0d", p_out, P);
    end
    if (errors == 0) $display("TB tb_conv_tile: PASS (%0d positions, conv->requant->LUT)", P);
    else             $display("TB tb_conv_tile: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
