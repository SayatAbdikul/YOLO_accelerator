//============================================================================
// tb_wbuf_conv.sv — Phase-3 step-3d capstone: the WEIGHT path closed from
// external memory, with double-buffering. Same conv as tb_dma_conv (Cin=32,
// 3x3, pad=1, NPASS=18, P=64) and the same feature-map fill, but the stationary
// weight tiles now come the realistic way:
//
//   ext-mem ─memport(rd)─▶ dma_fill ─▶ WBUF ─▶ wbuf_loader (shadow) ─w_load─▶ array
//
// The 18 weight tiles are laid out as 128-bit words in external memory (word
// pass*NWORDS+k = the 16 oc-weights of reduction row k), DMA-burst into the WBUF
// (a second sram_sp, sharing the one fill engine via a write demux), and fed to
// the array by wbuf_loader. Double-buffering: each pass's compute overlaps a
// `prep` that streams the NEXT tile out of WBUF into the loader's shadow; a one-
// cycle `swap` commits it at the pass boundary through the existing parallel
// w_load — so pe/mac_array/conv_engine are unchanged. The result must still
// equal apply_lut(requantize_per_channel(conv2d_int8(...))) = ce_y; the test
// also asserts NPASS swaps and ZERO swap stalls (every WBUF read fully hidden
// under compute). Run from repo root.
//============================================================================
module tb_wbuf_conv import argus_pkg::*; ();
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
  localparam int RD_LAT = 1;             // IBUF/WBUF synchronous-read latency
  localparam int POSW   = $clog2(MAXPOS);
  // DMA / memory-port geometry
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  // WBUF (weight buffer) geometry
  localparam int DWW    = N*ACT_W;                 // WBUF word width (= 128)
  localparam int WB_AW  = 10;                       // WBUF address width
  localparam int NWORDS = (N*K*W_W)/DWW;            // words per weight tile (= 16)
  localparam int WB_EXT_BASE = 512;                 // ext-mem region holding the tiles

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ---- conv_engine control (weights now sourced from the WBUF loader) ----
  logic                pass_start, first_pass, en;
  logic                w_load;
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

  // ---- wbuf_loader control + WBUF read port ----
  logic                wl_prep, wl_swap, wl_busy, wl_ready;
  logic [WB_AW-1:0]    wl_src_base;
  logic                wb_re;
  logic [WB_AW-1:0]    wb_raddr;
  logic [DWW-1:0]      wb_rdata;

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

  // ---- shared DMA fill engine + generic memory port ----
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
  // destination demux: route the one fill engine's writes to IBUF or WBUF
  logic                fill_wb;
  wire                 ib_we = dma_we & ~fill_wb;
  wire                 wb_we = dma_we &  fill_wb;

  // winform feeds the array
  wire [K*ACT_W-1:0] a_vec    = col_vec;
  wire               in_valid = col_valid;

  // ---- external data-pump (holds the feature map + the weight tiles) ----
  mem_pump_model #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .DEPTH(1<<IAW)) u_pump (
    .clk(clk), .rst_n(rst_n),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    // write channel unused here (fill-only test): tie off
    .wr_req_valid(1'b0), .wr_req_ready(),
    .wr_req_addr({EXT_AW{1'b0}}), .wr_req_len({LEN_W{1'b0}}),
    .wr_data_valid(1'b0), .wr_data_ready(), .wr_data({(N*ACT_W){1'b0}}));

  // ---- shared DMA fill engine: memory port -> selected buffer write port ----
  dma_fill #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .DST_AW(IAW), .LEN_W(LEN_W)) u_dma (
    .clk(clk), .rst_n(rst_n),
    .start(dma_start), .ext_base(dma_ext_base), .dst_base(dma_dst_base), .len(dma_len),
    .busy(dma_busy), .done(dma_done),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .dst_we(dma_we), .dst_waddr(dma_waddr), .dst_wdata(dma_wdata));

  // ---- IBUF: feature map (DMA writes / winform reads) ----
  sram_sp #(.DW(N*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(ib_we), .waddr(dma_waddr), .wdata(dma_wdata),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  // ---- WBUF: weight tiles (DMA writes / loader reads) ----
  sram_sp #(.DW(DWW), .AW(WB_AW), .RD_LAT(RD_LAT)) u_wb (
    .clk(clk), .we(wb_we), .waddr(dma_waddr[WB_AW-1:0]), .wdata(dma_wdata),
    .re(wb_re), .raddr(wb_raddr), .rdata(wb_rdata));

  // ---- WBUF double-buffered loader -> array weight interface ----
  wbuf_loader #(.N(N), .K(K), .DW(DWW), .WB_AW(WB_AW), .RD_LAT(RD_LAT)) u_wl (
    .clk(clk), .rst_n(rst_n),
    .prep(wl_prep), .src_base(wl_src_base), .prep_busy(wl_busy), .shadow_ready(wl_ready),
    .swap(wl_swap),
    .wb_re(wb_re), .wb_raddr(wb_raddr), .wb_rdata(wb_rdata),
    .w_load(w_load), .w_bus(w_bus));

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
  int IBWORDS, WBWORDS;
  int errors, pass, p, k, j, cyc, captured, tap, ict;
  int ib_writes, wb_writes, swaps, stalls;
  logic signed [ACT_W-1:0] gotc, expc;
  logic [DWW-1:0] wword;

  // self-check counters: words filled into IBUF / into WBUF, weight swaps
  always @(posedge clk) if (rst_n && ib_we)  ib_writes = ib_writes + 1;
  always @(posedge clk) if (rst_n && wb_we)  wb_writes = wb_writes + 1;
  always @(posedge clk) if (rst_n && w_load) swaps     = swaps     + 1;

  initial begin
    errors = 0; pass_start = 0; first_pass = 0; en = 0;
    lut_load = 0; drain_go = 0; bias_bus = 0; mant_bus = 0; n_bus = 0; z_out = 0;
    lut_addr = 0; lut_data = 0; n_pos = 0;
    wf_start = 0; mode = 0; kh = 0; kw = 0; stride = 1; dil = 1; pt = 0; pl = 0;
    Hin = 0; Win = 0; Hout = 0; Wout = 0; ic_plane_base = 0; pad_value = 0;
    dma_start = 0; dma_ext_base = 0; dma_dst_base = 0; dma_len = 0; fill_wb = 0;
    wl_prep = 0; wl_swap = 0; wl_src_base = 0;
    ib_writes = 0; wb_writes = 0; swaps = 0; stalls = 0;

    $readmemh("dv/unit/vectors/counts.hex", counts);
    NPASS = counts[13]; P = counts[14];
    Hin_v = counts[15]; Win_v = counts[16]; KH_v = counts[17]; KW_v = counts[18];
    str_v = counts[19]; pad_v = counts[20]; za_v = $signed(counts[21]); Cin_v = counts[22];
    nct = Cin_v / 16;
    Hout_v = (Hin_v + 2*pad_v - (KH_v-1) - 1)/str_v + 1;
    Wout_v = (Win_v + 2*pad_v - (KW_v-1) - 1)/str_v + 1;
    IBWORDS = nct * Hin_v * Win_v;
    WBWORDS = NPASS * NWORDS;

    $readmemh("dv/unit/vectors/ce_w.hex",    cew);
    $readmemh("dv/unit/vectors/ce_y.hex",    cey);
    $readmemh("dv/unit/vectors/ce_bias.hex", cbias);
    $readmemh("dv/unit/vectors/ce_mant.hex", cmant);
    $readmemh("dv/unit/vectors/ce_n.hex",    cn);
    $readmemh("dv/unit/vectors/ce_zout.hex", czout);
    $readmemh("dv/unit/vectors/lut.hex",     lutv);
    // feature map into external memory at [0, IBWORDS)
    $readmemh("dv/unit/vectors/wf_ibuf_conv.hex", u_pump.xmem);

    // pack the weight tiles into external memory at [WB_EXT_BASE, +WBWORDS):
    // word (pass*NWORDS + k) holds the N oc-weights of reduction row k, little-
    // endian by oc — exactly w_bus word k of that pass's tile (N*W_W == DWW).
    for (pass = 0; pass < NPASS; pass = pass + 1)
      for (k = 0; k < K; k = k + 1) begin
        wword = '0;
        for (j = 0; j < N; j = j + 1)
          wword[j*W_W +: W_W] = cew[pass*K*N + k*N + j][W_W-1:0];
        u_pump.xmem[WB_EXT_BASE + pass*NWORDS + k] = wword;
      end

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1;

    // ---- DMA-fill the feature map into IBUF ----
    fill_wb = 0;
    dma_ext_base = '0; dma_dst_base = '0; dma_len = IBWORDS[LEN_W-1:0];
    dma_start = 1; @(negedge clk); dma_start = 0;
    while (dma_busy) @(negedge clk);
    @(negedge clk);
    if (ib_writes != IBWORDS) begin
      errors = errors + 1;
      $display("  IBUF fill wrote %0d words, expected %0d", ib_writes, IBWORDS);
    end

    // ---- DMA-fill ALL weight tiles into WBUF (same engine, demuxed dest) ----
    fill_wb = 1;
    dma_ext_base = WB_EXT_BASE[EXT_AW-1:0]; dma_dst_base = '0; dma_len = WBWORDS[LEN_W-1:0];
    dma_start = 1; @(negedge clk); dma_start = 0;
    while (dma_busy) @(negedge clk);
    @(negedge clk);
    fill_wb = 0;
    if (wb_writes != WBWORDS) begin
      errors = errors + 1;
      $display("  WBUF fill wrote %0d words, expected %0d", wb_writes, WBWORDS);
    end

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

    // ---- PROLOGUE: prefetch + load tile 0 into the array via the loader ----
    wl_src_base = '0;
    wl_prep = 1; @(negedge clk); wl_prep = 0;
    while (!wl_ready) @(negedge clk);
    wl_swap = 1; @(negedge clk); wl_swap = 0;        // w_load: array <- tile 0

    // ---- accumulate all passes; prefetch tile (pass+1) DURING pass `pass` ----
    for (pass = 0; pass < NPASS; pass = pass + 1) begin
      tap = pass / nct;                              // tap outer, ic-tile inner
      ict = pass % nct;

      // start a new accumulation pass (array already holds tile `pass`)
      pass_start = 1; first_pass = (pass == 0); @(negedge clk); pass_start = 0;

      // PREFETCH the next tile into the shadow — overlaps the compute below
      if (pass + 1 < NPASS) begin
        wl_src_base = ((pass+1)*NWORDS);
        wl_prep = 1; @(negedge clk); wl_prep = 0;
      end

      // stream this pass (winform forms windows from the DMA-filled IBUF)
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

      // SWAP the prefetched tile into the array for the next pass. With
      // P+L >> NWORDS+RD_LAT the shadow is already full: stalls must stay 0.
      if (pass + 1 < NPASS) begin
        if (!wl_ready) stalls = stalls + 1;
        while (!wl_ready) @(negedge clk);
        wl_swap = 1; @(negedge clk); wl_swap = 0;    // w_load: array <- tile pass+1
      end
    end

    // ---- drain ABUF through requantize + LUT, check bit-exact vs oracle ----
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
              if (errors <= 8) $display("  WC p=%0d oc=%0d got=%0d exp=%0d", p, j, gotc, expc);
            end
          end
        captured = captured + 1;
      end
      @(negedge clk);
    end

    if (captured != P) begin
      errors = errors + 1;
      $display("  WC drain-count mismatch: %0d != %0d", captured, P);
    end
    if (swaps != NPASS) begin
      errors = errors + 1;
      $display("  WC swap-count mismatch: %0d != %0d", swaps, NPASS);
    end
    if (stalls != 0) begin
      errors = errors + 1;
      $display("  WC double-buffer not hidden: %0d/%0d passes stalled at swap", stalls, NPASS-1);
    end

    if (errors == 0)
      $display("TB tb_wbuf_conv: PASS (IBUF=%0d + WBUF=%0d DMA-filled, %0d tiles double-buffered, 0 swap stalls, %0d passes x %0d pos, bit-exact)",
               IBWORDS, WBWORDS, swaps, NPASS, P);
    else
      $display("TB tb_wbuf_conv: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
