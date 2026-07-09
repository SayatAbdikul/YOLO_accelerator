//============================================================================
// tb_conv_engine.sv — drive a real conv (Cin=32, K=3×3 → 18 passes) through the
// multi-pass datapath: per pass load the 16×16 weight tile, stream the 64
// activation columns, let the array drain into ABUF; then drain ABUF through
// per-channel requantize + activation LUT. Check the final INT8 codes bit-exact
// against apply_lut(requantize_per_channel(conv2d_int8(...))). Run from repo root.
//============================================================================
module tb_conv_engine import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int L    = K + N - 1;          // array input->output latency
  localparam int MAXP = 128;
  localparam int MAXPASS = 32;

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  logic                pass_start, first_pass, w_load, en, in_valid;
  logic [N*K*W_W-1:0]  w_bus;
  logic [N*BIAS_W-1:0] bias_bus;
  logic [N*MANT_W-1:0] mant_bus;
  logic [N*N_W-1:0]    n_bus;
  logic signed [31:0]  z_out;
  logic                lut_load;
  logic [7:0]          lut_addr;
  logic signed [7:0]   lut_data;
  logic [K*ACT_W-1:0]  a_vec;
  logic                drain_go, drain_valid;
  logic [CW-1:0]       n_pos;
  logic [AW-1:0]       drain_pos;
  logic [N*ACT_W-1:0]  y_codes;

  conv_engine #(.N(N), .K(K), .PMAX(PMAX)) dut (
    .clk(clk), .rst_n(rst_n),
    .pass_start(pass_start), .first_pass(first_pass),
    .w_load(w_load), .w_bus(w_bus),
    .en(en), .in_valid(in_valid), .a_vec(a_vec),
    .bias_bus(bias_bus), .mant_bus(mant_bus), .n_bus(n_bus), .z_out(z_out),
    .lut_load(lut_load), .lut_addr(lut_addr), .lut_data(lut_data),
    .drain_go(drain_go), .n_pos(n_pos),
    .drain_valid(drain_valid), .drain_pos(drain_pos), .y_codes(y_codes));

  logic [31:0] counts [0:15];
  logic [31:0] cew [0:MAXPASS*N*K-1];
  logic [31:0] cea [0:MAXPASS*MAXP*K-1];
  logic [31:0] cey [0:MAXP*N-1];
  logic [31:0] cbias [0:N-1], cmant [0:N-1], cn [0:N-1], czout [0:0], lutv [0:255];
  int NPASS, P, errors, pass, p, k, j, cyc, captured;
  logic signed [ACT_W-1:0] gotc, expc;

  initial begin
    errors = 0; pass_start = 0; first_pass = 0; w_load = 0; en = 0; in_valid = 0;
    lut_load = 0; drain_go = 0; w_bus = 0; a_vec = 0; bias_bus = 0; mant_bus = 0;
    n_bus = 0; z_out = 0; lut_addr = 0; lut_data = 0; n_pos = 0;

    $readmemh("dv/unit/vectors/counts.hex", counts);
    NPASS = counts[13]; P = counts[14];
    $readmemh("dv/unit/vectors/ce_w.hex",    cew);
    $readmemh("dv/unit/vectors/ce_a.hex",    cea);
    $readmemh("dv/unit/vectors/ce_y.hex",    cey);
    $readmemh("dv/unit/vectors/ce_bias.hex", cbias);
    $readmemh("dv/unit/vectors/ce_mant.hex", cmant);
    $readmemh("dv/unit/vectors/ce_n.hex",    cn);
    $readmemh("dv/unit/vectors/ce_zout.hex", czout);
    $readmemh("dv/unit/vectors/lut.hex",     lutv);

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1;

    // broadcast-load the activation LUT into every lane
    for (k = 0; k < 256; k = k + 1) begin
      @(negedge clk); lut_load = 1; lut_addr = k[7:0]; lut_data = $signed(lutv[k][7:0]);
    end
    @(negedge clk); lut_load = 0;

    // per-channel requant params + output zero-point (held for the whole layer)
    for (j = 0; j < N; j = j + 1) begin
      bias_bus[j*BIAS_W +: BIAS_W] = cbias[j];
      mant_bus[j*MANT_W +: MANT_W] = cmant[j];
      n_bus  [j*N_W    +: N_W]     = cn[j][N_W-1:0];
    end
    z_out = $signed(czout[0]);

    // ---- accumulate all passes into ABUF --------------------------------
    for (pass = 0; pass < NPASS; pass = pass + 1) begin
      // load this pass's stationary weight tile (en=0 during the load)
      en = 0; in_valid = 0;
      for (k = 0; k < K; k = k + 1)
        for (j = 0; j < N; j = j + 1)
          w_bus[(k*N + j)*W_W +: W_W] = cew[pass*K*N + k*N + j][W_W-1:0];
      w_load = 1; @(negedge clk); w_load = 0;

      // reset output-position counter, latch first-pass (clears ABUF on pass 0)
      pass_start = 1; first_pass = (pass == 0); @(negedge clk); pass_start = 0;

      // stream P activation columns
      en = 1;
      for (p = 0; p < P; p = p + 1) begin
        for (k = 0; k < K; k = k + 1)
          a_vec[k*ACT_W +: ACT_W] = cea[(pass*P + p)*K + k][ACT_W-1:0];
        in_valid = 1; @(negedge clk);
      end
      in_valid = 0;
      // drain the array pipeline so all P column-sums land in ABUF
      for (cyc = 0; cyc < L + 2; cyc = cyc + 1) @(negedge clk);
    end
    en = 0;

    // ---- drain ABUF through requantize + LUT, capture each position -----
    n_pos = P[CW-1:0];
    drain_go = 1; @(negedge clk); drain_go = 0;
    captured = 0;
    for (cyc = 0; cyc < P + 8; cyc = cyc + 1) begin
      if (drain_valid) begin
        p = drain_pos;
        if (p < P)
          for (j = 0; j < N; j = j + 1) begin
            gotc = $signed(y_codes[j*ACT_W +: ACT_W]);
            expc = $signed(cey[p*N + j][ACT_W-1:0]);
            if (gotc !== expc) begin
              errors = errors + 1;
              if (errors <= 8) $display("  CE p=%0d oc=%0d got=%0d exp=%0d", p, j, gotc, expc);
            end
          end
        captured = captured + 1;
      end
      @(negedge clk);
    end

    if (captured != P) begin
      errors = errors + 1;
      $display("  CE drain-count mismatch: %0d != %0d", captured, P);
    end
    if (errors == 0) $display("TB tb_conv_engine: PASS (%0d passes x %0d pos, Cin>16/K>1 conv)", NPASS, P);
    else             $display("TB tb_conv_engine: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
