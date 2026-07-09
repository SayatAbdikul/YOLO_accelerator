//============================================================================
// tb_pe.sv — verify the weight-stationary PE and the K-deep column.
//   Part A: single PE — registered MAC (psum_in + a*w) and 1-cycle activation
//           pass-through, checked against an in-TB reference each cycle.
//   Part B: pe_col (K=16) — the descending-psum dot product, checked bit-exact
//           against numpy dot products exported by dv/export_vectors.py.
// Run from repo root.
//============================================================================
module tb_pe import argus_pkg::*; ();
  localparam int K = 16;
  localparam int MAXPE = 8192;

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ---- DUT A: single PE ----
  logic                    a_en, a_wload;
  logic signed [W_W-1:0]   a_win;
  logic signed [ACT_W-1:0] a_ain, a_aout;
  logic signed [ACC_W-1:0] a_psin, a_psout;
  pe u_pe (.clk(clk), .rst_n(rst_n), .en(a_en), .w_load(a_wload),
           .w_in(a_win), .a_in(a_ain), .psum_in(a_psin),
           .a_out(a_aout), .psum_out(a_psout));

  // ---- DUT B: pe_col ----
  logic               c_en, c_wload;
  logic [K*W_W-1:0]   c_wbus;
  logic [K*ACT_W-1:0] c_abus;
  logic signed [ACC_W-1:0] c_psum;
  pe_col #(.K(K)) u_col (.clk(clk), .rst_n(rst_n), .en(c_en), .w_load(c_wload),
                         .w_bus(c_wbus), .a_bus(c_abus), .psum_bot(c_psum));

  logic [31:0] counts [0:7];
  logic [31:0] pe_w [0:MAXPE-1], pe_a [0:MAXPE-1], pe_dot [0:MAXPE-1];
  int T, errors, t, k, n;
  logic signed [W_W-1:0]   W0;
  logic signed [ACT_W-1:0] prev_a;
  logic signed [ACC_W-1:0] prev_ps;
  logic have_prev;

  initial begin
    errors = 0;

    // ================= Part A: single PE =================
    rst_n = 0; a_en = 0; a_wload = 0; a_win = 0; a_ain = 0; a_psin = 0;
    c_en = 0; c_wload = 0; c_wbus = 0; c_abus = 0;
    @(negedge clk); @(negedge clk);
    rst_n = 1;
    W0 = 8'sd37;
    a_win = W0; a_wload = 1;            // load stationary weight
    @(negedge clk); a_wload = 0;

    have_prev = 0; a_en = 1;
    for (n = 0; n < 60; n = n + 1) begin
      @(negedge clk);
      if (have_prev) begin
        if (a_psout !== (prev_ps + prev_a * W0)) begin
          errors = errors + 1;
          if (errors <= 8) $display("  PE.psum n=%0d got=%0d exp=%0d",
                                    n, a_psout, prev_ps + prev_a * W0);
        end
        if (a_aout !== prev_a) begin
          errors = errors + 1;
          if (errors <= 8) $display("  PE.aout n=%0d got=%0d exp=%0d", n, a_aout, prev_a);
        end
      end
      a_ain  = $random;                 // truncated to ACT_W signed
      a_psin = $random % (1 << 20);
      prev_a = a_ain; prev_ps = a_psin; have_prev = 1;
    end
    a_en = 0;

    // ================= Part B: pe_col vs numpy dot =================
    $readmemh("dv/unit/vectors/counts.hex", counts);
    T = counts[4];
    $readmemh("dv/unit/vectors/pe_w.hex",   pe_w);
    $readmemh("dv/unit/vectors/pe_a.hex",   pe_a);
    $readmemh("dv/unit/vectors/pe_dot.hex", pe_dot);

    for (t = 0; t < T; t = t + 1) begin
      // clear accumulators
      rst_n = 0; c_en = 0; c_wload = 0;
      @(negedge clk); @(negedge clk);
      rst_n = 1;
      // load the column's K weights
      for (k = 0; k < K; k = k + 1)
        c_wbus[k*W_W +: W_W] = pe_w[t*K + k][W_W-1:0];
      c_wload = 1;
      @(negedge clk);
      c_wload = 0;
      // present activations (held) and stream until psum reaches the bottom
      for (k = 0; k < K; k = k + 1)
        c_abus[k*ACT_W +: ACT_W] = pe_a[t*K + k][ACT_W-1:0];
      c_en = 1;
      repeat (K + 5) @(negedge clk);
      c_en = 0;
      if (c_psum !== $signed(pe_dot[t])) begin
        errors = errors + 1;
        if (errors <= 8) $display("  COL t=%0d got=%0d exp=%0d", t, c_psum, $signed(pe_dot[t]));
      end
    end

    if (errors == 0) $display("TB tb_pe: PASS (single-PE 60 cyc, pe_col %0d trials x %0d deep)", T, K);
    else             $display("TB tb_pe: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
