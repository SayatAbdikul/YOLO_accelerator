//============================================================================
// tb_seq_wtiled.sv — Phase-4 W-axis tiling: the conv sequencer runs a layer
// whose output P = Hout*Wout EXCEEDS PMAX=128 and is tiled in BOTH H and W, so
// the FSM walks a 2-D grid of tile_h x tile_w tiles — and the ext->ext result
// must still be bit-identical to the (un-tiled) numpy oracle.
//
// Same datapath + DUT (conv_seq) as tb_seq_tiled, but the descriptor carries a
// tile_w < Wout as well as a tile_h < Hout. Per 2-D tile the FSM DMA-fills a
// 2-D HALOED input band (rows AND cols clamped to the real image; when the band
// is narrower than the image it is filled one row at a time), runs the
// oc_tile x pass conv over th*tw <= PMAX positions, and DMA-drains each oc_tile
// row-by-row into its strided slot of the output tensor. The tw_ layer:
// Cin=32 (nct=2 -> banded multi-fill), Cout=32 (2 oc tiles -> strided drains),
// 16x16 -> P=256>128, tile_h=tile_w=6 -> tiles {6,6,4} x {6,6,4} = 9 tiles
// (interior halo on all sides + partial last row AND col + genuinely narrow
// bands cols_loaded<Win, so the 2-D per-row fill path fires).
//
// This is the path real models (v3/v4-tiny, Wout>>PMAX) hit; the RTL code path
// (wtiled: 2-D band fill + per-row strided drain) is identical whether tile_w<Wout
// because Wout>PMAX (compiler emits tile_w=128) or because the descriptor sets a
// smaller tile_w here — the 9-tile grid is a strictly harder superset.
//
// Guards: weight swaps == NGROUP*n_tiles (n_tiles = n_htiles*n_wtiles), OBUF
// writes / drain beats == n_oct*P (every output position produced + drained
// exactly once across all 2-D tiles). Run from repo root.
//============================================================================
module tb_seq_wtiled import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int L    = K + N - 1;
  localparam int MAXP = 256;          // >= max P_tile budget; tw P=256 overall
  localparam int MAXG = 128;
  localparam int MAXOC= 64;
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;
  localparam int POSW   = $clog2(MAXPOS);
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  localparam int DWW    = N*ACT_W;
  localparam int WB_AW  = 11;
  localparam int OBAW   = 10;
  localparam int NWORDS = (N*K*W_W)/DWW;
  localparam int WB_EXT_BASE  = 1024;
  localparam int OUT_EXT_BASE = 2048;
  localparam int REC_BITS = 384;

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ======================================================================
  // Control signals — driven by the FSM (wires).
  // ======================================================================
  wire                pass_start, first_pass, en;
  wire                drain_go;
  wire [CW-1:0]       n_pos;
  wire [AW-1:0]       drain_pos;
  wire                drain_valid;
  wire [N*ACT_W-1:0]  y_codes;
  wire                w_load;
  wire [N*K*W_W-1:0]  w_bus;

  reg  [N*BIAS_W-1:0] bias_bus;
  reg  [N*MANT_W-1:0] mant_bus;
  reg  [N*N_W-1:0]    n_bus;
  reg  signed [31:0]  z_out;
  reg                 lut_load;
  reg  [7:0]          lut_addr;
  reg  signed [7:0]   lut_data;
  reg  signed [ACT_W-1:0] za;
  wire [11:0]         cur_oct;

  // wbuf_loader
  wire                wl_prep, wl_swap, wl_busy, wl_ready;
  wire [WB_AW-1:0]    wl_src_base;
  wire                wb_re;
  wire [WB_AW-1:0]    wb_raddr;
  wire [DWW-1:0]      wb_rdata;

  // winform
  wire                wf_start, wf_busy, wf_mode;
  wire [3:0]          wf_kh, wf_kw, wf_stride, wf_dil;
  wire signed [COORD_W-1:0] wf_pt, wf_pl;
  wire [COORD_W-1:0]  wf_Hin, wf_Win, wf_Hout, wf_Wout;
  wire [IAW-1:0]      wf_icpb;
  wire signed [ACT_W-1:0] wf_pad_value;
  wire [IAW-1:0]      ib_addr;
  wire [N*ACT_W-1:0]  ib_rdata;
  wire                col_valid, col_last;
  wire [POSW-1:0]     col_pos;
  wire [N*ACT_W-1:0]  col_vec;

  // DMA fill + memory port (read)
  wire                dma_start, dma_busy, dma_done;
  wire [EXT_AW-1:0]   dma_ext_base;
  wire [IAW-1:0]      dma_dst_base;
  wire [LEN_W-1:0]    dma_len;
  wire                mp_req_valid, mp_req_ready, mp_data_valid, mp_data_ready;
  wire [EXT_AW-1:0]   mp_req_addr;
  wire [LEN_W-1:0]    mp_req_len;
  wire [N*ACT_W-1:0]  mp_data;
  wire                dma_we;
  wire [IAW-1:0]      dma_waddr;
  wire [N*ACT_W-1:0]  dma_wdata;
  wire                fill_wb;
  wire                ib_we = dma_we & ~fill_wb;
  wire                wb_we = dma_we &  fill_wb;

  // result path
  wire [OBAW-1:0]     out_base;
  wire                ob_we;
  wire [OBAW-1:0]     ob_waddr;
  wire [N*ACT_W-1:0]  ob_wdata;
  wire                ob_re;
  wire [OBAW-1:0]     ob_raddr;
  wire [N*ACT_W-1:0]  ob_rdata;
  wire                dr_start, dr_busy, dr_done;
  wire [EXT_AW-1:0]   dr_ext_base;
  wire [OBAW-1:0]     dr_src_base;
  wire [LEN_W-1:0]    dr_len;
  wire                wmp_req_valid, wmp_req_ready, wmp_data_valid, wmp_data_ready;
  wire [EXT_AW-1:0]   wmp_req_addr;
  wire [LEN_W-1:0]    wmp_req_len;
  wire [N*ACT_W-1:0]  wmp_data;

  // sequencer command
  reg                 seq_start;
  wire                seq_busy, seq_done;
  reg  [REC_BITS-1:0] rec;

  wire [K*ACT_W-1:0] a_vec    = col_vec;
  wire               in_valid = col_valid;

  // ======================================================================
  // Datapath — identical instances to tb_seq_tiled.
  // ======================================================================
  mem_pump_model #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .DEPTH(1<<IAW)) u_pump (
    .clk(clk), .rst_n(rst_n),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .wr_req_valid(wmp_req_valid), .wr_req_ready(wmp_req_ready),
    .wr_req_addr(wmp_req_addr), .wr_req_len(wmp_req_len),
    .wr_data_valid(wmp_data_valid), .wr_data_ready(wmp_data_ready), .wr_data(wmp_data));

  dma_fill #(.DW(N*ACT_W), .EXT_AW(EXT_AW), .DST_AW(IAW), .LEN_W(LEN_W)) u_dma (
    .clk(clk), .rst_n(rst_n),
    .start(dma_start), .ext_base(dma_ext_base), .dst_base(dma_dst_base), .len(dma_len),
    .busy(dma_busy), .done(dma_done),
    .rd_req_valid(mp_req_valid), .rd_req_ready(mp_req_ready),
    .rd_req_addr(mp_req_addr), .rd_req_len(mp_req_len),
    .rd_data_valid(mp_data_valid), .rd_data_ready(mp_data_ready), .rd_data(mp_data),
    .dst_we(dma_we), .dst_waddr(dma_waddr), .dst_wdata(dma_wdata));

  sram_sp #(.DW(N*ACT_W), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(ib_we), .waddr(dma_waddr), .wdata(dma_wdata),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  sram_sp #(.DW(DWW), .AW(WB_AW), .RD_LAT(RD_LAT)) u_wb (
    .clk(clk), .we(wb_we), .waddr(dma_waddr[WB_AW-1:0]), .wdata(dma_wdata),
    .re(wb_re), .raddr(wb_raddr), .rdata(wb_rdata));

  wbuf_loader #(.N(N), .K(K), .DW(DWW), .WB_AW(WB_AW), .RD_LAT(RD_LAT)) u_wl (
    .clk(clk), .rst_n(rst_n),
    .prep(wl_prep), .src_base(wl_src_base), .prep_busy(wl_busy), .shadow_ready(wl_ready),
    .swap(wl_swap),
    .wb_re(wb_re), .wb_raddr(wb_raddr), .wb_rdata(wb_rdata),
    .w_load(w_load), .w_bus(w_bus));

  winform #(.NLANES(N), .IAW(IAW), .COORD_W(COORD_W), .MAXPOS(MAXPOS), .RD_LAT(RD_LAT)) u_wf (
    .clk(clk), .rst_n(rst_n), .start(wf_start), .busy(wf_busy),
    .mode(wf_mode), .kh(wf_kh), .kw(wf_kw), .stride(wf_stride), .dil(wf_dil),
    .pt(wf_pt), .pl(wf_pl), .Hin(wf_Hin), .Win(wf_Win), .Hout(wf_Hout), .Wout(wf_Wout),
    .ic_plane_base(wf_icpb), .pad_value(wf_pad_value),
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

  // ======================================================================
  // DUT: the tiling-capable conv sequencer.
  // ======================================================================
  conv_seq #(.N(N), .K(K), .PMAX(PMAX), .IAW(IAW), .COORD_W(COORD_W),
             .EXT_AW(EXT_AW), .LEN_W(LEN_W), .WB_AW(WB_AW), .OBAW(OBAW),
             .REC_BITS(REC_BITS)) u_seq (
    .clk(clk), .rst_n(rst_n),
    .start(seq_start), .rec(rec), .za(za), .busy(seq_busy), .done(seq_done),
    .dma_start(dma_start), .dma_busy(dma_busy), .dma_done(dma_done),
    .dma_ext_base(dma_ext_base), .dma_dst_base(dma_dst_base), .dma_len(dma_len),
    .fill_wb(fill_wb),
    .wl_prep(wl_prep), .wl_swap(wl_swap), .wl_ready(wl_ready), .wl_src_base(wl_src_base),
    .wf_start(wf_start), .wf_busy(wf_busy), .wf_mode(wf_mode),
    .wf_kh(wf_kh), .wf_kw(wf_kw), .wf_stride(wf_stride), .wf_dil(wf_dil),
    .wf_pt(wf_pt), .wf_pl(wf_pl), .wf_Hin(wf_Hin), .wf_Win(wf_Win),
    .wf_Hout(wf_Hout), .wf_Wout(wf_Wout), .wf_icpb(wf_icpb), .wf_pad_value(wf_pad_value),
    .pass_start(pass_start), .first_pass(first_pass), .en(en),
    .drain_go(drain_go), .n_pos(n_pos), .out_base(out_base), .cur_oct(cur_oct),
    .dr_start(dr_start), .dr_busy(dr_busy), .dr_done(dr_done),
    .dr_ext_base(dr_ext_base), .dr_src_base(dr_src_base), .dr_len(dr_len));

  // standalone decode cross-check (independent of the FSM's internal copy)
  wire [3:0]  c_op;   wire [11:0] c_cin, c_cout, c_hin, c_win, c_hout, c_wout;
  wire [2:0]  c_k;    wire [1:0]  c_str, c_pad, c_dil, c_als;
  wire [7:0]  c_th, c_tw, c_tc, c_flags;
  wire [31:0] c_ina, c_ina2, c_wa, c_outa, c_ba, c_ra;
  descriptor #(.REC_BITS(REC_BITS)) u_dchk (
    .rec(rec), .op(c_op), .cin(c_cin), .cout(c_cout), .hin(c_hin), .win(c_win),
    .hout(c_hout), .wout(c_wout), .k(c_k), .stride(c_str), .pad(c_pad),
    .dilation(c_dil), .act_lut_sel(c_als), .tile_h(c_th), .tile_w(c_tw),
    .tile_c(c_tc), .flags(c_flags), .in_addr(c_ina), .in_addr2(c_ina2),
    .w_addr(c_wa), .out_addr(c_outa), .bias_addr(c_ba), .req_addr(c_ra));

  // ======================================================================
  // Per-oc requant param select (== the oc_tile loop body of run_conv).
  // ======================================================================
  logic [31:0] ilbias [0:MAXOC-1], ilmant [0:MAXOC-1], iln [0:MAXOC-1];
  integer mj;
  always @* begin
    for (mj = 0; mj < N; mj = mj + 1) begin
      bias_bus[mj*BIAS_W +: BIAS_W] = ilbias[cur_oct*16 + mj];
      mant_bus[mj*MANT_W +: MANT_W] = ilmant[cur_oct*16 + mj];
      n_bus  [mj*N_W    +: N_W]     = iln  [cur_oct*16 + mj][N_W-1:0];
    end
  end

  // ======================================================================
  // Golden vectors (the 2-D tiled layer).
  // ======================================================================
  logic [31:0] ilc  [0:31];
  logic [31:0] ilw  [0:MAXG*N*K-1];
  logic [31:0] ily  [0:MAXOC*MAXP-1];
  logic [31:0] ilzout [0:0];
  logic [31:0] lutv [0:255];
  int Cout_v, Cin_v, NPASS, P, H_v, W_v, KH_v, KW_v, str_v, pad_v, za_v, nct, n_oct;
  int tile_h_v, tile_w_v;
  int IBWORDS, WBWORDS, NGROUP, Hout_i, Wout_i, n_htiles, n_wtiles, n_tiles;
  int errors, oct, p, k, j, g;
  int ob_writes, dr_beats, swaps;
  logic [DWW-1:0] wword, got_word, exp_word;

  always @(posedge clk) if (rst_n && ob_we)  ob_writes = ob_writes + 1;
  always @(posedge clk) if (rst_n && w_load) swaps     = swaps     + 1;
  always @(posedge clk) if (rst_n && wmp_data_valid && wmp_data_ready) dr_beats = dr_beats + 1;

  initial begin
    errors=0; seq_start=0; rec='0;
    bias_bus=0; mant_bus=0; n_bus=0; z_out=0;
    lut_load=0; lut_addr=0; lut_data=0; za=0;
    ob_writes=0; dr_beats=0; swaps=0;

    $readmemh("dv/unit/vectors/tw_counts.hex", ilc);
    Cout_v=ilc[0]; Cin_v=ilc[1]; NPASS=ilc[2]; P=ilc[3];
    H_v=ilc[4]; W_v=ilc[5]; KH_v=ilc[6]; KW_v=ilc[7];
    str_v=ilc[8]; pad_v=ilc[9]; za_v=$signed(ilc[10]); nct=ilc[11]; n_oct=ilc[12];
    tile_h_v=ilc[13]; tile_w_v=ilc[14];
    Hout_i=( (H_v + 2*pad_v - (KH_v-1) - 1)/str_v + 1 );
    Wout_i=( (W_v + 2*pad_v - (KW_v-1) - 1)/str_v + 1 );
    n_htiles = (Hout_i + tile_h_v - 1)/tile_h_v;
    n_wtiles = (Wout_i + tile_w_v - 1)/tile_w_v;
    n_tiles  = n_htiles * n_wtiles;
    IBWORDS = nct * H_v * W_v;
    NGROUP  = n_oct * NPASS;
    WBWORDS = NGROUP * NWORDS;

    if (KH_v != KW_v) begin
      errors=errors+1; $display("  vectors not square (KH=%0d KW=%0d)", KH_v, KW_v);
    end
    if (Hout_i*Wout_i != P) begin
      errors=errors+1; $display("  Hout*Wout=%0d != P=%0d", Hout_i*Wout_i, P);
    end
    if (P <= PMAX) begin
      errors=errors+1; $display("  tiled TB expects P>PMAX, got P=%0d PMAX=%0d", P, PMAX);
    end
    if (tile_w_v >= Wout_i) begin
      errors=errors+1; $display("  W-tiled TB expects tile_w<Wout, got tw=%0d Wout=%0d", tile_w_v, Wout_i);
    end

    $readmemh("dv/unit/vectors/tw_w.hex",    ilw);
    $readmemh("dv/unit/vectors/tw_y.hex",    ily);
    $readmemh("dv/unit/vectors/tw_bias.hex", ilbias);
    $readmemh("dv/unit/vectors/tw_mant.hex", ilmant);
    $readmemh("dv/unit/vectors/tw_n.hex",    iln);
    $readmemh("dv/unit/vectors/tw_zout.hex", ilzout);
    $readmemh("dv/unit/vectors/lut.hex",     lutv);
    // feature map -> external memory at [0, IBWORDS); weights packed at WB_EXT_BASE
    $readmemh("dv/unit/vectors/tw_ibuf.hex", u_pump.xmem);
    for (g = 0; g < NGROUP; g = g + 1)
      for (k = 0; k < K; k = k + 1) begin
        wword = '0;
        for (j = 0; j < N; j = j + 1)
          wword[j*W_W +: W_W] = ilw[(g*K + k)*N + j][W_W-1:0];
        u_pump.xmem[WB_EXT_BASE + g*NWORDS + k] = wword;
      end

    // ---- build ONE conv descriptor with tile_h AND tile_w (LSB-first) ----
    rec='0;
    rec[0   +: 4]  = 4'd0;                 // op = CONV
    rec[4   +: 12] = Cin_v[11:0];
    rec[16  +: 12] = Cout_v[11:0];
    rec[28  +: 12] = H_v[11:0];
    rec[40  +: 12] = W_v[11:0];
    rec[52  +: 12] = Hout_i[11:0];
    rec[64  +: 12] = Wout_i[11:0];
    rec[76  +: 3]  = KH_v[2:0];
    rec[79  +: 2]  = str_v[1:0];
    rec[81  +: 2]  = pad_v[1:0];
    rec[83  +: 2]  = 2'd1;                 // dilation
    rec[85  +: 2]  = 2'd1;                 // act_lut_sel (leaky; LUT loaded below)
    rec[87  +: 8]  = tile_h_v[7:0];        // tile_h
    rec[95  +: 8]  = tile_w_v[7:0];        // tile_w  <-- the W-axis field
    rec[111 +: 8]  = 8'd0;                 // flags
    rec[119 +: 32] = 32'd0;                // in_addr  (word 0)
    rec[183 +: 32] = WB_EXT_BASE[31:0];    // w_addr   (word 1024)
    rec[215 +: 32] = OUT_EXT_BASE[31:0];   // out_addr (word 2048)

    rst_n=0; @(negedge clk); @(negedge clk); rst_n=1;

    // standalone decode cross-check
    if (c_op   !== 4'd0)        begin errors=errors+1; $display("  dec op   %0d", c_op);   end
    if (c_cin  !== Cin_v[11:0]) begin errors=errors+1; $display("  dec cin  %0d", c_cin);  end
    if (c_cout !== Cout_v[11:0])begin errors=errors+1; $display("  dec cout %0d", c_cout); end
    if (c_k    !== KH_v[2:0])   begin errors=errors+1; $display("  dec k    %0d", c_k);    end
    if (c_wout !== Wout_i[11:0])begin errors=errors+1; $display("  dec wout %0d", c_wout); end
    if (c_th   !== tile_h_v[7:0])begin errors=errors+1;$display("  dec th   %0d", c_th);   end
    if (c_tw   !== tile_w_v[7:0])begin errors=errors+1;$display("  dec tw   %0d", c_tw);   end
    if (c_wa   !== WB_EXT_BASE) begin errors=errors+1; $display("  dec wa   %0d", c_wa);   end
    if (c_outa !== OUT_EXT_BASE)begin errors=errors+1; $display("  dec outa %0d", c_outa); end

    // ---- quant sideband (as run_conv had it from the vectors) ----
    for (k=0; k<256; k=k+1) begin
      @(negedge clk); lut_load=1; lut_addr=k[7:0]; lut_data=$signed(lutv[k][7:0]);
    end
    @(negedge clk); lut_load=0;
    z_out = $signed(ilzout[0]);
    za    = za_v[ACT_W-1:0];

    // ---- kick the sequencer and wait for the whole (2-D tiled) layer ----
    @(negedge clk); seq_start=1; @(negedge clk); seq_start=0;
    while (!seq_done) @(negedge clk);
    @(negedge clk); @(negedge clk);

    // ---- FSM-control guards (2-D tile-aware) ----
    if (swaps != NGROUP*n_tiles) begin
      errors=errors+1; $display("  swaps=%0d != NGROUP*n_tiles=%0d", swaps, NGROUP*n_tiles);
    end
    if (ob_writes != n_oct*P) begin
      errors=errors+1; $display("  ob_writes=%0d != %0d", ob_writes, n_oct*P);
    end
    if (dr_beats != n_oct*P) begin
      errors=errors+1; $display("  dr_beats=%0d != %0d", dr_beats, n_oct*P);
    end

    // ---- the definitive check: ext memory == oracle, bit-exact ----
    for (oct=0; oct<n_oct; oct=oct+1)
      for (p=0; p<P; p=p+1) begin
        exp_word='0;
        for (j=0; j<N; j=j+1)
          exp_word[j*ACT_W +: ACT_W] = ily[(oct*16 + j)*P + p][ACT_W-1:0];
        got_word = u_pump.xmem[OUT_EXT_BASE + oct*P + p];
        if (got_word !== exp_word) begin
          errors=errors+1;
          if (errors<=8) $display("  WTILED oct=%0d p=%0d got=%h exp=%h", oct, p, got_word, exp_word);
        end
      end

    if (errors==0)
      $display("TB tb_seq_wtiled: PASS (conv_seq FSM ran a P=%0d (>PMAX=%0d) layer as a %0dx%0d=%0d 2-D grid of tile_h=%0d x tile_w=%0d tiles (2-D halo + partial last row AND col + narrow per-row band fill); Cout=%0d=%0d oc_tiles x %0d passes; %0d weight swaps = NGROUP*n_tiles, %0d OBUF writes / drain beats, full layer ext->ext bit-exact vs the un-tiled oracle)",
               P, PMAX, n_htiles, n_wtiles, n_tiles, tile_h_v, tile_w_v, Cout_v, n_oct, NPASS, swaps, ob_writes);
    else
      $display("TB tb_seq_wtiled: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
