//============================================================================
// tb_conv_winform.sv — the Phase-3 integration capstone: a real convolution run
// end-to-end in RTL from a feature map in IBUF, with NO software-preformed
// activation columns. winform (im2col-in-hardware) forms each pass's window
// directly from IBUF and streams it into conv_engine, which runs the multi-pass
// weight-stationary GEMM, accumulates in ABUF, then requantizes + LUT-activates.
//
//   IBUF ─winform(window/pad)─▶ col_vec ─▶ conv_engine.a_vec
//                              col_valid ─▶ conv_engine.in_valid
//
// Same conv as tb_conv_engine (Cin=32, 3x3, pad=1, NPASS=18, P=64) but the
// activations now come from the window former, not ce_a.hex. Because winform's
// per-(tap,ic_tile) output is bit-identical to that pass's ce_a column, the
// result must still equal apply_lut(requantize_per_channel(conv2d_int8(...))) —
// i.e. ce_y. This closes the loop: feature map in -> INT8 codes out, all in RTL.
// Run from repo root.
//============================================================================
module tb_conv_winform import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int L    = K + N - 1;
  localparam int MAXP = 128;
  localparam int MAXPASS = 32;
  // winform geometry params
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;            // IBUF synchronous-read latency
  localparam int POSW   = $clog2(MAXPOS);

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ---- conv_engine control (TB-driven) ----
  logic                pass_start, first_pass, w_load, en;
  logic [N*K*W_W-1:0]  w_bus;
  logic [N*BIAS_W-1:0] bias_bus;
  logic [N*MANT_W-1:0] mant_bus;
  logic [N*N_W-1:0]    n_bus;
  logic signed [31:0]  z_out;
  logic                lut_load;
  logic [7:0]          lut_addr;
  logic signed [7:0]   lut_data;
  logic                drain_go, drain_valid;
  logic [CW-1:0]       n_pos;
  logic [AW-1:0]       drain_pos;
  logic [N*ACT_W-1:0]  y_codes;

  // ---- winform control (TB-driven) ----
  logic                wf_start, busy, mode;
  logic [3:0]          kh, kw, stride, dil;
  logic signed [COORD_W-1:0] pt, pl;
  logic [COORD_W-1:0]  Hin, Win, Hout, Wout;
  logic [IAW-1:0]      ic_plane_base;
  logic signed [ACT_W-1:0] pad_value;
  logic [IAW-1:0]      ib_addr;
  logic [N*ACT_W-1:0]  ib_rdata;
  logic                col_valid, col_last;
  logic [POSW-1:0]     col_pos;
  logic [N*ACT_W-1:0]  col_vec;

  // ---- the wire that makes it an integration: winform feeds the array ----
  wire [K*ACT_W-1:0] a_vec    = col_vec;     // K==N==16 lanes, lane k = input ch ict*16+k
  wire               in_valid = col_valid;

  // real synchronous-read IBUF (sram_sp): RD_LAT-cycle registered read, re tied
  // high. winform aligns its column stream to this latency. Loaded by
  // hierarchical $readmemh(u_ib.mem) from the conv-input feature map.
  sram_sp #(.DW(N*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(1'b0), .waddr({IAW{1'b0}}), .wdata({N*ACT_W{1'b0}}),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  winform #(.NLANES(N), .IAW(IAW), .COORD_W(COORD_W), .MAXPOS(MAXPOS), .RD_LAT(RD_LAT)) u_wf (
    .clk(clk), .rst_n(rst_n), .start(wf_start), .busy(busy),
    .mode(mode), .kh(kh), .kw(kw), .stride(stride), .dil(dil),
    .pt(pt), .pl(pl), .Hin(Hin), .Win(Win), .Hout(Hout), .Wout(Wout),
    .ic_plane_base(ic_plane_base), .pad_value(pad_value),
    .ib_addr(ib_addr), .ib_rdata(ib_rdata),
    .col_valid(col_valid), .col_pos(col_pos), .col_last(col_last), .col_vec(col_vec));

  conv_engine #(.N(N), .K(K), .PMAX(PMAX)) u_ce (
    .clk(clk), .rst_n(rst_n),
    .pass_start(pass_start), .first_pass(first_pass),
    .w_load(w_load), .w_bus(w_bus),
    .en(en), .in_valid(in_valid), .a_vec(a_vec),
    .bias_bus(bias_bus), .mant_bus(mant_bus), .n_bus(n_bus), .z_out(z_out),
    .lut_load(lut_load), .lut_addr(lut_addr), .lut_data(lut_data),
    .drain_go(drain_go), .n_pos(n_pos),
    .drain_valid(drain_valid), .drain_pos(drain_pos), .y_codes(y_codes));

  logic [31:0] counts [0:31];
  logic [31:0] cew [0:MAXPASS*N*K-1];
  logic [31:0] cey [0:MAXP*N-1];
  logic [31:0] cbias [0:N-1], cmant [0:N-1], cn [0:N-1], czout [0:0], lutv [0:255];
  int NPASS, P, Hin_v, Win_v, KH_v, KW_v, str_v, pad_v, za_v, Cin_v, nct, Hout_v, Wout_v;
  int errors, pass, p, k, j, cyc, captured, tap, ict;
  logic signed [ACT_W-1:0] gotc, expc;

  initial begin
    errors = 0; pass_start = 0; first_pass = 0; w_load = 0; en = 0;
    lut_load = 0; drain_go = 0; w_bus = 0; bias_bus = 0; mant_bus = 0;
    n_bus = 0; z_out = 0; lut_addr = 0; lut_data = 0; n_pos = 0;
    wf_start = 0; mode = 0; kh = 0; kw = 0; stride = 1; dil = 1; pt = 0; pl = 0;
    Hin = 0; Win = 0; Hout = 0; Wout = 0; ic_plane_base = 0; pad_value = 0;

    $readmemh("dv/unit/vectors/counts.hex", counts);
    NPASS = counts[13]; P = counts[14];
    Hin_v = counts[15]; Win_v = counts[16]; KH_v = counts[17]; KW_v = counts[18];
    str_v = counts[19]; pad_v = counts[20]; za_v = $signed(counts[21]); Cin_v = counts[22];
    nct = Cin_v / 16;
    Hout_v = (Hin_v + 2*pad_v - (KH_v-1) - 1)/str_v + 1;
    Wout_v = (Win_v + 2*pad_v - (KW_v-1) - 1)/str_v + 1;

    $readmemh("dv/unit/vectors/ce_w.hex",    cew);
    $readmemh("dv/unit/vectors/ce_y.hex",    cey);
    $readmemh("dv/unit/vectors/ce_bias.hex", cbias);
    $readmemh("dv/unit/vectors/ce_mant.hex", cmant);
    $readmemh("dv/unit/vectors/ce_n.hex",    cn);
    $readmemh("dv/unit/vectors/ce_zout.hex", czout);
    $readmemh("dv/unit/vectors/lut.hex",     lutv);
    $readmemh("dv/unit/vectors/wf_ibuf_conv.hex", u_ib.mem);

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

    // ---- accumulate all passes into ABUF, activations formed by winform -----
    for (pass = 0; pass < NPASS; pass = pass + 1) begin
      tap = pass / nct;                       // tap outer, ic-tile inner (export order)
      ict = pass % nct;

      // load this pass's stationary weight tile (en=0 during the load)
      en = 0;
      for (k = 0; k < K; k = k + 1)
        for (j = 0; j < N; j = j + 1)
          w_bus[(k*N + j)*W_W +: W_W] = cew[pass*K*N + k*N + j][W_W-1:0];
      w_load = 1; @(negedge clk); w_load = 0;

      // reset output-position counter, latch first-pass (clears ABUF on pass 0)
      pass_start = 1; first_pass = (pass == 0); @(negedge clk); pass_start = 0;

      // program the window former for this (tap, ic_tile)
      mode = 1'b0; kh = (tap/KW_v); kw = (tap%KW_v);
      stride = str_v[3:0]; dil = 1;
      pt = pad_v[COORD_W-1:0]; pl = pad_v[COORD_W-1:0];
      Hin = Hin_v[COORD_W-1:0]; Win = Win_v[COORD_W-1:0];
      Hout = Hout_v[COORD_W-1:0]; Wout = Wout_v[COORD_W-1:0];
      ic_plane_base = (ict*(Hin_v*Win_v)); pad_value = za_v[ACT_W-1:0];

      // enable the array and launch the sweep: winform streams P columns
      en = 1; wf_start = 1; @(negedge clk); wf_start = 0;
      while (busy) @(negedge clk);             // P column-cycles (in_valid = col_valid)
      for (cyc = 0; cyc < L + 2; cyc = cyc + 1) @(negedge clk);  // drain the array
      en = 0;
    end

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
              if (errors <= 8) $display("  CWF p=%0d oc=%0d got=%0d exp=%0d", p, j, gotc, expc);
            end
          end
        captured = captured + 1;
      end
      @(negedge clk);
    end

    if (captured != P) begin
      errors = errors + 1;
      $display("  CWF drain-count mismatch: %0d != %0d", captured, P);
    end
    if (errors == 0)
      $display("TB tb_conv_winform: PASS (%0d passes x %0d pos, IBUF->winform->conv_engine end-to-end)", NPASS, P);
    else
      $display("TB tb_conv_winform: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
