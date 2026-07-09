//============================================================================
// tb_dma_drain.sv — Phase-3 step-3c capstone: the FULL off-chip round trip. The
// feature map starts in external memory; the INT8 result must come back out to
// external memory, with every hop in RTL and no $readmemh shortcut into or out
// of an on-chip buffer:
//
//   ext-mem ─memport(rd)─▶ dma_fill ─▶ IBUF ─winform─▶ conv_engine
//                                                          │ drain
//                                                          ▼
//                       out_stage (concat placement) ─▶ OBUF
//                                                          │
//                       OBUF ─▶ dma_drain ─memport(wr)─▶ ext-mem
//
// Same conv as tb_dma_conv (Cin=32, 3x3, pad=1, NPASS=18, P=64). The drained
// codes are placed at OBUF base `out_base = P` (a non-zero CONCAT-PLACEMENT
// offset: this oc_tile's group sits after a hypothetical earlier group) and
// drained to a fresh external region `OUT_EXT_BASE`. The check reads xmem back
// and compares each position's packed N codes to the oracle ce_y — proving
// conv_engine -> out_stage -> OBUF -> dma_drain -> external memory is bit-exact
// end to end, through a registered-read OBUF and a stalling write sink. The
// external write model deasserts wr_data_ready 1-in-4 to exercise the drain's
// credit-gated skid FIFO. Run from repo root.
//============================================================================
module tb_dma_drain import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int L    = K + N - 1;
  localparam int MAXP = 128;
  localparam int MAXPASS = 32;
  // winform / IBUF geometry
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;             // IBUF/OBUF synchronous-read latency
  localparam int POSW   = $clog2(MAXPOS);
  // DMA / memory-port geometry
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  localparam int OBAW   = 10;            // OBUF address width
  localparam int OUT_EXT_BASE = 256;     // ext-mem region for the drained result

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

  // ---- fill DMA + read memory-port + IBUF write port ----
  logic                dma_start, dma_busy, dma_done;
  logic [EXT_AW-1:0]   dma_ext_base;
  logic [IAW-1:0]      dma_dst_base;
  logic [LEN_W-1:0]    dma_len;
  logic                mp_req_valid, mp_req_ready, mp_data_valid, mp_data_ready;
  logic [EXT_AW-1:0]   mp_req_addr;
  logic [LEN_W-1:0]    mp_req_len;
  logic [N*ACT_W-1:0]  mp_data;
  logic                dma_we;
  logic [IAW-1:0]      dma_waddr;
  logic [N*ACT_W-1:0]  dma_wdata;

  // ---- result path: out_stage -> OBUF -> dma_drain -> write memory-port ----
  logic [OBAW-1:0]     out_base;
  logic                ob_we;
  logic [OBAW-1:0]     ob_waddr;
  logic [N*ACT_W-1:0]  ob_wdata;
  logic                ob_re;
  logic [OBAW-1:0]     ob_raddr;
  logic [N*ACT_W-1:0]  ob_rdata;
  logic                dr_start, dr_busy, dr_done;
  logic [EXT_AW-1:0]   dr_ext_base;
  logic [OBAW-1:0]     dr_src_base;
  logic [LEN_W-1:0]    dr_len;
  logic                wmp_req_valid, wmp_req_ready, wmp_data_valid, wmp_data_ready;
  logic [EXT_AW-1:0]   wmp_req_addr;
  logic [LEN_W-1:0]    wmp_req_len;
  logic [N*ACT_W-1:0]  wmp_data;

  // winform feeds the array
  wire [K*ACT_W-1:0] a_vec    = col_vec;
  wire               in_valid = col_valid;

  // ---- external memory (full-duplex; holds the feature map, receives result) ----
  mem_pump_model #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .DEPTH(1<<IAW)) u_pump (
    .clk(clk), .rst_n(rst_n),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .wr_req_valid(wmp_req_valid), .wr_req_ready(wmp_req_ready),
    .wr_req_addr(wmp_req_addr), .wr_req_len(wmp_req_len),
    .wr_data_valid(wmp_data_valid), .wr_data_ready(wmp_data_ready), .wr_data(wmp_data));

  // ---- DMA fill: read memory port -> IBUF write port ----
  dma_fill #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .DST_AW(IAW), .LEN_W(LEN_W)) u_dma (
    .clk(clk), .rst_n(rst_n),
    .start(dma_start), .ext_base(dma_ext_base), .dst_base(dma_dst_base), .len(dma_len),
    .busy(dma_busy), .done(dma_done),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .dst_we(dma_we), .dst_waddr(dma_waddr), .dst_wdata(dma_wdata));

  // ---- IBUF: synchronous-read SRAM, DMA writes / winform reads ----
  sram_sp #(.DW(N*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(dma_we), .waddr(dma_waddr), .wdata(dma_wdata),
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

  // ---- result path: place the drained codes into OBUF (concat placement) ----
  out_stage #(.DW(N*ACT_W), .POS_W(AW), .OBUF_AW(OBAW)) u_os (
    .drain_valid(drain_valid), .drain_pos(drain_pos), .y_codes(y_codes),
    .out_base(out_base),
    .obuf_we(ob_we), .obuf_waddr(ob_waddr), .obuf_wdata(ob_wdata));

  // ---- OBUF: synchronous-read SRAM, out_stage writes / dma_drain reads ----
  sram_sp #(.DW(N*ACT_W), .AW(OBAW), .RD_LAT(RD_LAT)) u_ob (
    .clk(clk), .we(ob_we), .waddr(ob_waddr), .wdata(ob_wdata),
    .re(ob_re), .raddr(ob_raddr), .rdata(ob_rdata));

  // ---- DMA drain: OBUF read port -> write memory port -> external memory ----
  dma_drain #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .SRC_AW(OBAW), .LEN_W(LEN_W), .RD_LAT(RD_LAT)) u_dr (
    .clk(clk), .rst_n(rst_n),
    .start(dr_start), .ext_base(dr_ext_base), .src_base(dr_src_base), .len(dr_len),
    .busy(dr_busy), .done(dr_done),
    .src_re(ob_re), .src_raddr(ob_raddr), .src_rdata(ob_rdata),
    .wr_req_valid(wmp_req_valid), .wr_req_ready(wmp_req_ready),
    .wr_req_addr(wmp_req_addr), .wr_req_len(wmp_req_len),
    .wr_data_valid(wmp_data_valid), .wr_data_ready(wmp_data_ready), .wr_data(wmp_data));

  logic [31:0] counts [0:31];
  logic [31:0] cew [0:MAXPASS*N*K-1];
  logic [31:0] cey [0:MAXP*N-1];
  logic [31:0] cbias [0:N-1], cmant [0:N-1], cn [0:N-1], czout [0:0], lutv [0:255];
  int NPASS, P, Hin_v, Win_v, KH_v, KW_v, str_v, pad_v, za_v, Cin_v, nct, Hout_v, Wout_v;
  int IBWORDS;
  int errors, pass, p, k, j, cyc, tap, ict;
  int dma_writes, ob_writes, dr_beats;
  logic [N*ACT_W-1:0] exp_word, got_word;

  // self-check counters: words filled into IBUF, words placed into OBUF, words
  // drained out to external memory
  always @(posedge clk) if (rst_n && dma_we) dma_writes = dma_writes + 1;
  always @(posedge clk) if (rst_n && ob_we)  ob_writes  = ob_writes  + 1;
  always @(posedge clk) if (rst_n && wmp_data_valid && wmp_data_ready) dr_beats = dr_beats + 1;

  initial begin
    errors = 0; pass_start = 0; first_pass = 0; w_load = 0; en = 0;
    lut_load = 0; drain_go = 0; w_bus = 0; bias_bus = 0; mant_bus = 0;
    n_bus = 0; z_out = 0; lut_addr = 0; lut_data = 0; n_pos = 0;
    wf_start = 0; mode = 0; kh = 0; kw = 0; stride = 1; dil = 1; pt = 0; pl = 0;
    Hin = 0; Win = 0; Hout = 0; Wout = 0; ic_plane_base = 0; pad_value = 0;
    dma_start = 0; dma_ext_base = 0; dma_dst_base = 0; dma_len = 0;
    out_base = 0; dr_start = 0; dr_ext_base = 0; dr_src_base = 0; dr_len = 0;
    dma_writes = 0; ob_writes = 0; dr_beats = 0;

    $readmemh("dv/unit/vectors/counts.hex", counts);
    NPASS = counts[13]; P = counts[14];
    Hin_v = counts[15]; Win_v = counts[16]; KH_v = counts[17]; KW_v = counts[18];
    str_v = counts[19]; pad_v = counts[20]; za_v = $signed(counts[21]); Cin_v = counts[22];
    nct = Cin_v / 16;
    Hout_v = (Hin_v + 2*pad_v - (KH_v-1) - 1)/str_v + 1;
    Wout_v = (Win_v + 2*pad_v - (KW_v-1) - 1)/str_v + 1;
    IBWORDS = nct * Hin_v * Win_v;

    $readmemh("dv/unit/vectors/ce_w.hex",    cew);
    $readmemh("dv/unit/vectors/ce_y.hex",    cey);
    $readmemh("dv/unit/vectors/ce_bias.hex", cbias);
    $readmemh("dv/unit/vectors/ce_mant.hex", cmant);
    $readmemh("dv/unit/vectors/ce_n.hex",    cn);
    $readmemh("dv/unit/vectors/ce_zout.hex", czout);
    $readmemh("dv/unit/vectors/lut.hex",     lutv);
    // feature map lives in EXTERNAL memory at [0, IBWORDS)
    $readmemh("dv/unit/vectors/wf_ibuf_conv.hex", u_pump.xmem);

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1;

    // ---- DMA-fill the feature map from external memory into IBUF ----
    dma_ext_base = '0; dma_dst_base = '0; dma_len = IBWORDS[LEN_W-1:0];
    dma_start = 1; @(negedge clk); dma_start = 0;
    while (dma_busy) @(negedge clk);
    @(negedge clk);
    if (dma_writes != IBWORDS) begin
      errors = errors + 1;
      $display("  fill wrote %0d words, expected %0d", dma_writes, IBWORDS);
    end

    // broadcast-load the activation LUT into every lane
    for (k = 0; k < 256; k = k + 1) begin
      @(negedge clk); lut_load = 1; lut_addr = k[7:0]; lut_data = $signed(lutv[k][7:0]);
    end
    @(negedge clk); lut_load = 0;

    // per-channel requant params + output zero-point (held for the layer)
    for (j = 0; j < N; j = j + 1) begin
      bias_bus[j*BIAS_W +: BIAS_W] = cbias[j];
      mant_bus[j*MANT_W +: MANT_W] = cmant[j];
      n_bus  [j*N_W    +: N_W]     = cn[j][N_W-1:0];
    end
    z_out = $signed(czout[0]);

    // ---- accumulate all passes into ABUF (winform forms windows from IBUF) ----
    for (pass = 0; pass < NPASS; pass = pass + 1) begin
      tap = pass / nct;
      ict = pass % nct;

      en = 0;
      for (k = 0; k < K; k = k + 1)
        for (j = 0; j < N; j = j + 1)
          w_bus[(k*N + j)*W_W +: W_W] = cew[pass*K*N + k*N + j][W_W-1:0];
      w_load = 1; @(negedge clk); w_load = 0;

      pass_start = 1; first_pass = (pass == 0); @(negedge clk); pass_start = 0;

      mode = 1'b0; kh = (tap/KW_v); kw = (tap%KW_v);
      stride = str_v[3:0]; dil = 1;
      pt = pad_v[COORD_W-1:0]; pl = pad_v[COORD_W-1:0];
      Hin = Hin_v[COORD_W-1:0]; Win = Win_v[COORD_W-1:0];
      Hout = Hout_v[COORD_W-1:0]; Wout = Wout_v[COORD_W-1:0];
      ic_plane_base = (ict*(Hin_v*Win_v)); pad_value = za_v[ACT_W-1:0];

      en = 1; wf_start = 1; @(negedge clk); wf_start = 0;
      while (busy) @(negedge clk);
      for (cyc = 0; cyc < L + 2; cyc = cyc + 1) @(negedge clk);
      en = 0;
    end

    // ---- drain ABUF -> requant+LUT -> out_stage places into OBUF at out_base --
    //      out_base = P is a non-zero CONCAT-PLACEMENT offset (this group sits
    //      after a hypothetical earlier 16-channel group of P positions).
    out_base = P[OBAW-1:0];
    n_pos = P[CW-1:0];
    drain_go = 1; @(negedge clk); drain_go = 0;
    for (cyc = 0; cyc < P + 8; cyc = cyc + 1) @(negedge clk);
    if (ob_writes != P) begin
      errors = errors + 1;
      $display("  OBUF placed %0d words, expected %0d", ob_writes, P);
    end

    // ---- DMA-drain OBUF[out_base +: P] out to external memory[OUT_EXT_BASE +: P] ----
    dr_src_base = out_base;
    dr_ext_base = OUT_EXT_BASE[EXT_AW-1:0];
    dr_len = P[LEN_W-1:0];
    dr_start = 1; @(negedge clk); dr_start = 0;
    while (dr_busy) @(negedge clk);
    @(negedge clk);                      // let the final external write settle
    if (dr_beats != P) begin
      errors = errors + 1;
      $display("  drain wrote %0d words, expected %0d", dr_beats, P);
    end

    // ---- check: each position's packed N codes landed in external memory ----
    for (p = 0; p < P; p = p + 1) begin
      exp_word = '0;
      for (j = 0; j < N; j = j + 1)
        exp_word[j*ACT_W +: ACT_W] = cey[p*N + j][ACT_W-1:0];
      got_word = u_pump.xmem[OUT_EXT_BASE + p];
      if (got_word !== exp_word) begin
        errors = errors + 1;
        if (errors <= 8) $display("  DRAIN p=%0d got=%h exp=%h", p, got_word, exp_word);
      end
    end

    if (errors == 0)
      $display("TB tb_dma_drain: PASS (%0d-word fill, %0d passes x %0d pos, OBUF@%0d -> drain -> ext@%0d, full round trip bit-exact)",
               IBWORDS, NPASS, P, P, OUT_EXT_BASE);
    else
      $display("TB tb_dma_drain: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
