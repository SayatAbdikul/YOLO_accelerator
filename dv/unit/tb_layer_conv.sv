//============================================================================
// tb_layer_conv.sv — Phase-3 step-4a capstone: a FULL conv layer (Cout>16, i.e.
// multiple oc_tiles) through the WHOLE integrated dataflow, ext-mem to ext-mem.
// This is the first test to exercise the OUTERMOST loop of the doc-02 §3.1 nest
// (oc_tile), composing every block delivered in steps 3a–3d at once:
//
//   ext-mem ─memport(rd)─▶ dma_fill ─┬─▶ IBUF ─winform─▶ conv_engine ─drain─┐
//                                     └─▶ WBUF ─wbuf_loader ─w_load────────┘ │
//   out_stage(out_base=oct·P) ─▶ OBUF ─▶ dma_drain ─memport(wr)─▶ ext-mem ◀──┘
//
// One physical 16×16 array is time-multiplexed over the `Cout/16` output-channel
// groups (what the Phase-4 sequencer will do): for each oc_tile, run NPASS
// weight-stationary passes (weights double-buffered from WBUF), accumulate in
// ABUF (cleared per oc_tile), then drain that group's 16 channels to OBUF at base
// `oct·P` (concat placement). After all groups, ONE DMA burst drains the whole
// [n_oct·P] OBUF out to external memory. The result must equal
// apply_lut(requantize_per_channel(conv2d_int8(...))) for the full Cout layer,
// and lands as the [Cout/16, P, 16] channel-plane-major tensor — identical in
// layout to an IBUF image, so the output of one layer is a valid input to the
// next (the basis for inter-layer chaining, step 4b). Run from repo root.
//============================================================================
module tb_layer_conv import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int L    = K + N - 1;
  localparam int MAXP = 128;
  localparam int MAXG = 128;             // max weight groups (oc_tile × NPASS)
  localparam int MAXOC= 128;             // max output channels
  // winform / IBUF geometry
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;
  localparam int POSW   = $clog2(MAXPOS);
  // DMA / memory-port geometry
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  // WBUF + OBUF geometry
  localparam int DWW    = N*ACT_W;       // 128-bit word
  localparam int WB_AW  = 11;            // WBUF holds n_oct·NPASS·NWORDS words (1152)
  localparam int OBAW   = 10;            // OBUF holds n_oct·P words (256)
  localparam int NWORDS = (N*K*W_W)/DWW; // words per weight tile (16)
  localparam int WB_EXT_BASE  = 512;     // ext-mem region: weight tiles
  localparam int OUT_EXT_BASE = 2048;    // ext-mem region: drained layer output

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ---- conv_engine control (weights from the WBUF loader) ----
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

  // ---- winform control ----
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

  // ---- shared DMA fill engine + generic memory port (read) ----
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
  // destination demux: one fill engine -> IBUF or WBUF
  logic                fill_wb;
  wire                 ib_we = dma_we & ~fill_wb;
  wire                 wb_we = dma_we &  fill_wb;

  // ---- result path: out_stage -> OBUF -> dma_drain -> memory port (write) ----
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

  // ---- external memory (full-duplex: feature map + weights in, result out) ----
  mem_pump_model #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .DEPTH(1<<IAW)) u_pump (
    .clk(clk), .rst_n(rst_n),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .wr_req_valid(wmp_req_valid), .wr_req_ready(wmp_req_ready),
    .wr_req_addr(wmp_req_addr), .wr_req_len(wmp_req_len),
    .wr_data_valid(wmp_data_valid), .wr_data_ready(wmp_data_ready), .wr_data(wmp_data));

  // ---- shared DMA fill engine ----
  dma_fill #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .DST_AW(IAW), .LEN_W(LEN_W)) u_dma (
    .clk(clk), .rst_n(rst_n),
    .start(dma_start), .ext_base(dma_ext_base), .dst_base(dma_dst_base), .len(dma_len),
    .busy(dma_busy), .done(dma_done),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .dst_we(dma_we), .dst_waddr(dma_waddr), .dst_wdata(dma_wdata));

  // ---- IBUF (feature map) ----
  sram_sp #(.DW(N*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(ib_we), .waddr(dma_waddr), .wdata(dma_wdata),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  // ---- WBUF (all oc_tiles' weight tiles) ----
  sram_sp #(.DW(DWW), .AW(WB_AW), .RD_LAT(RD_LAT)) u_wb (
    .clk(clk), .we(wb_we), .waddr(dma_waddr[WB_AW-1:0]), .wdata(dma_wdata),
    .re(wb_re), .raddr(wb_raddr), .rdata(wb_rdata));

  // ---- WBUF double-buffered loader ----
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

  out_stage #(.DW(N*ACT_W), .POS_W(AW), .OBUF_AW(OBAW)) u_os (
    .drain_valid(drain_valid), .drain_pos(drain_pos), .y_codes(y_codes),
    .out_base(out_base),
    .obuf_we(ob_we), .obuf_waddr(ob_waddr), .obuf_wdata(ob_wdata));

  sram_sp #(.DW(N*ACT_W), .AW(OBAW), .RD_LAT(RD_LAT)) u_ob (
    .clk(clk), .we(ob_we), .waddr(ob_waddr), .wdata(ob_wdata),
    .re(ob_re), .raddr(ob_raddr), .rdata(ob_rdata));

  dma_drain #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .SRC_AW(OBAW), .LEN_W(LEN_W), .RD_LAT(RD_LAT)) u_dr (
    .clk(clk), .rst_n(rst_n),
    .start(dr_start), .ext_base(dr_ext_base), .src_base(dr_src_base), .len(dr_len),
    .busy(dr_busy), .done(dr_done),
    .src_re(ob_re), .src_raddr(ob_raddr), .src_rdata(ob_rdata),
    .wr_req_valid(wmp_req_valid), .wr_req_ready(wmp_req_ready),
    .wr_req_addr(wmp_req_addr), .wr_req_len(wmp_req_len),
    .wr_data_valid(wmp_data_valid), .wr_data_ready(wmp_data_ready), .wr_data(wmp_data));

  // ---- golden vectors ----
  logic [31:0] ilc  [0:31];
  logic [31:0] ilw  [0:MAXG*N*K-1];
  logic [31:0] ily  [0:MAXOC*MAXP-1];
  logic [31:0] ilbias [0:MAXOC-1], ilmant [0:MAXOC-1], iln [0:MAXOC-1], ilzout [0:0];
  logic [31:0] lutv [0:255];
  int Cout_v, Cin_v, NPASS, P, H_v, W_v, KH_v, KW_v, str_v, pad_v, za_v, nct, n_oct;
  int IBWORDS, WBWORDS, NGROUP;
  int errors, oct, pass, p, k, j, cyc, tap, ict, g;
  int ib_writes, wb_writes, ob_writes, dr_beats, swaps, stalls;
  logic [DWW-1:0] wword, got_word, exp_word;

  // self-check counters
  always @(posedge clk) if (rst_n && ib_we)  ib_writes = ib_writes + 1;
  always @(posedge clk) if (rst_n && wb_we)  wb_writes = wb_writes + 1;
  always @(posedge clk) if (rst_n && ob_we)  ob_writes = ob_writes + 1;
  always @(posedge clk) if (rst_n && w_load) swaps     = swaps     + 1;
  always @(posedge clk) if (rst_n && wmp_data_valid && wmp_data_ready) dr_beats = dr_beats + 1;

  initial begin
    errors=0; pass_start=0; first_pass=0; en=0;
    lut_load=0; drain_go=0; bias_bus=0; mant_bus=0; n_bus=0; z_out=0;
    lut_addr=0; lut_data=0; n_pos=0;
    wf_start=0; mode=0; kh=0; kw=0; stride=1; dil=1; pt=0; pl=0;
    Hin=0; Win=0; Hout=0; Wout=0; ic_plane_base=0; pad_value=0;
    dma_start=0; dma_ext_base=0; dma_dst_base=0; dma_len=0; fill_wb=0;
    wl_prep=0; wl_swap=0; wl_src_base=0;
    out_base=0; dr_start=0; dr_ext_base=0; dr_src_base=0; dr_len=0;
    ib_writes=0; wb_writes=0; ob_writes=0; dr_beats=0; swaps=0; stalls=0;

    $readmemh("dv/unit/vectors/il_counts.hex", ilc);
    Cout_v=ilc[0]; Cin_v=ilc[1]; NPASS=ilc[2]; P=ilc[3];
    H_v=ilc[4]; W_v=ilc[5]; KH_v=ilc[6]; KW_v=ilc[7];
    str_v=ilc[8]; pad_v=ilc[9]; za_v=$signed(ilc[10]); nct=ilc[11]; n_oct=ilc[12];
    Hout=( (H_v + 2*pad_v - (KH_v-1) - 1)/str_v + 1 );
    Wout=( (W_v + 2*pad_v - (KW_v-1) - 1)/str_v + 1 );
    IBWORDS = nct * H_v * W_v;
    NGROUP  = n_oct * NPASS;               // total weight tiles
    WBWORDS = NGROUP * NWORDS;

    $readmemh("dv/unit/vectors/il_w.hex",    ilw);
    $readmemh("dv/unit/vectors/il_y.hex",    ily);
    $readmemh("dv/unit/vectors/il_bias.hex", ilbias);
    $readmemh("dv/unit/vectors/il_mant.hex", ilmant);
    $readmemh("dv/unit/vectors/il_n.hex",    iln);
    $readmemh("dv/unit/vectors/il_zout.hex", ilzout);
    $readmemh("dv/unit/vectors/lut.hex",     lutv);
    // feature map into external memory at [0, IBWORDS)
    $readmemh("dv/unit/vectors/il_ibuf.hex", u_pump.xmem);

    // pack ALL weight tiles into external memory at [WB_EXT_BASE, +WBWORDS):
    // word (g*NWORDS + k) = the 16 oc-weights of reduction row k of group g
    // (g = oct*NPASS + pass), little-endian by oc — exactly w_bus word k.
    for (g = 0; g < NGROUP; g = g + 1)
      for (k = 0; k < K; k = k + 1) begin
        wword = '0;
        for (j = 0; j < N; j = j + 1)
          wword[j*W_W +: W_W] = ilw[(g*K + k)*N + j][W_W-1:0];
        u_pump.xmem[WB_EXT_BASE + g*NWORDS + k] = wword;
      end

    rst_n=0; @(negedge clk); @(negedge clk); rst_n=1;

    // ---- DMA-fill the feature map into IBUF ----
    fill_wb=0;
    dma_ext_base='0; dma_dst_base='0; dma_len=IBWORDS[LEN_W-1:0];
    dma_start=1; @(negedge clk); dma_start=0;
    while (dma_busy) @(negedge clk);
    @(negedge clk);
    if (ib_writes != IBWORDS) begin
      errors=errors+1; $display("  IBUF fill wrote %0d, expected %0d", ib_writes, IBWORDS);
    end

    // ---- DMA-fill ALL weight tiles into WBUF (same engine, demuxed dest) ----
    fill_wb=1;
    dma_ext_base=WB_EXT_BASE[EXT_AW-1:0]; dma_dst_base='0; dma_len=WBWORDS[LEN_W-1:0];
    dma_start=1; @(negedge clk); dma_start=0;
    while (dma_busy) @(negedge clk);
    @(negedge clk);
    fill_wb=0;
    if (wb_writes != WBWORDS) begin
      errors=errors+1; $display("  WBUF fill wrote %0d, expected %0d", wb_writes, WBWORDS);
    end

    // broadcast-load the activation LUT into every lane
    for (k=0; k<256; k=k+1) begin
      @(negedge clk); lut_load=1; lut_addr=k[7:0]; lut_data=$signed(lutv[k][7:0]);
    end
    @(negedge clk); lut_load=0;
    z_out=$signed(ilzout[0]);

    // ---- PROLOGUE: load group 0 (oc_tile 0, pass 0) into the array ----
    wl_src_base='0;
    wl_prep=1; @(negedge clk); wl_prep=0;
    while (!wl_ready) @(negedge clk);
    wl_swap=1; @(negedge clk); wl_swap=0;

    // ---- oc_tile OUTER loop (one physical array, time-multiplexed) ----
    for (oct=0; oct<n_oct; oct=oct+1) begin
      // this oc_tile's per-channel requant params (held through its drain)
      for (j=0; j<N; j=j+1) begin
        bias_bus[j*BIAS_W +: BIAS_W] = ilbias[oct*16 + j];
        mant_bus[j*MANT_W +: MANT_W] = ilmant[oct*16 + j];
        n_bus  [j*N_W    +: N_W]     = iln  [oct*16 + j][N_W-1:0];
      end

      for (pass=0; pass<NPASS; pass=pass+1) begin
        g   = oct*NPASS + pass;
        tap = pass / nct;
        ict = pass % nct;

        pass_start=1; first_pass=(pass==0); @(negedge clk); pass_start=0;

        // PREFETCH the next group's tile (overlaps the compute below)
        if (g+1 < NGROUP) begin
          wl_src_base = (g+1)*NWORDS;
          wl_prep=1; @(negedge clk); wl_prep=0;
        end

        // stream this pass (winform forms windows from the DMA-filled IBUF)
        mode=1'b0; kh=(tap/KW_v); kw=(tap%KW_v);
        stride=str_v[3:0]; dil=1;
        pt=pad_v[COORD_W-1:0]; pl=pad_v[COORD_W-1:0];
        Hin=H_v[COORD_W-1:0]; Win=W_v[COORD_W-1:0];
        ic_plane_base=(ict*(H_v*W_v)); pad_value=za_v[ACT_W-1:0];

        en=1; wf_start=1; @(negedge clk); wf_start=0;
        while (busy) @(negedge clk);
        for (cyc=0; cyc<L+2; cyc=cyc+1) @(negedge clk);
        en=0;

        // SWAP the prefetched group into the array (0 stalls => fully hidden)
        if (g+1 < NGROUP) begin
          if (!wl_ready) stalls=stalls+1;
          while (!wl_ready) @(negedge clk);
          wl_swap=1; @(negedge clk); wl_swap=0;
        end
      end

      // ---- drain this oc_tile's 16 channels to OBUF at base oct·P ----
      out_base = (oct*P);
      n_pos = P[CW-1:0];
      drain_go=1; @(negedge clk); drain_go=0;
      for (cyc=0; cyc<P+8; cyc=cyc+1) @(negedge clk);
      if (ob_writes != (oct+1)*P) begin
        errors=errors+1;
        $display("  OBUF after oc_tile %0d: %0d words, expected %0d", oct, ob_writes, (oct+1)*P);
      end
    end

    // ---- DMA-drain the WHOLE OBUF [0, n_oct·P) out to external memory ----
    dr_src_base='0;
    dr_ext_base=OUT_EXT_BASE[EXT_AW-1:0];
    dr_len=(n_oct*P);
    dr_start=1; @(negedge clk); dr_start=0;
    while (dr_busy) @(negedge clk);
    @(negedge clk);
    if (dr_beats != n_oct*P) begin
      errors=errors+1; $display("  drain wrote %0d, expected %0d", dr_beats, n_oct*P);
    end

    // ---- check: each (oc_tile, pos) word in external memory == oracle ----
    for (oct=0; oct<n_oct; oct=oct+1)
      for (p=0; p<P; p=p+1) begin
        exp_word='0;
        for (j=0; j<N; j=j+1)
          exp_word[j*ACT_W +: ACT_W] = ily[(oct*16 + j)*P + p][ACT_W-1:0];
        got_word = u_pump.xmem[OUT_EXT_BASE + oct*P + p];
        if (got_word !== exp_word) begin
          errors=errors+1;
          if (errors<=8) $display("  LAYER oct=%0d p=%0d got=%h exp=%h", oct, p, got_word, exp_word);
        end
      end

    if (swaps != NGROUP) begin
      errors=errors+1; $display("  swap-count mismatch: %0d != %0d", swaps, NGROUP);
    end
    if (stalls != 0) begin
      errors=errors+1; $display("  double-buffer not hidden: %0d/%0d swaps stalled", stalls, NGROUP-1);
    end

    if (errors==0)
      $display("TB tb_layer_conv: PASS (Cout=%0d=%0d oc_tiles, IBUF=%0d + WBUF=%0d DMA-filled, %0d tiles double-buffered, 0 swap stalls, %0dx%0d passes x %0d pos, full layer ext->ext bit-exact)",
               Cout_v, n_oct, IBWORDS, WBWORDS, NGROUP, n_oct, NPASS, P);
    else
      $display("TB tb_layer_conv: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
