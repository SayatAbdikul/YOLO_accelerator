//============================================================================
// tb_seq_subgraph.sv — Phase-4 step 4.2: the descriptor-STREAM sequencer runs
// the WHOLE heterogeneous subgraph, and must match tb_subgraph BIT-FOR-BIT.
//
// Same datapath and SAME golden vectors as tb_subgraph (dv/unit/vectors/sg_*),
// but the per-layer run_conv/run_pool/run_up2/run_elt/run_concat task chain (and
// the use_sec drain MUX) is no longer orchestrated by an initial block — the
// `seq` FSM walks a stream of SIX descriptors and drives conv_seq / sec_seq for
// each, layer by layer, until the LAST_LAYER flag. The TB only: stages external
// memory, packs the descriptor stream, supplies the quant/sec sideband, pulses
// `start`, and (on all_done) checks every layer's ext-mem region == the oracle.
//
//   x0(16,8,8)
//    d0 conv 16->32 3x3 s1p1 +LReLU  -> c1@R1   (conv_seq)
//    d1 maxpool 2x2 s2 (c1)          -> p2@R2   (sec_seq POOL)
//    d2 conv 32->16 3x3 s1p1 +LReLU  -> c3@R3   (conv_seq)
//    d3 upsample2x (c3)              -> u4@R4   (sec_seq UP2)
//    d4 eltwise(u4, c1[0:16])        -> e5@R5   (sec_seq ELT: skip+slice)
//    d5 concat(e5, u4)               -> out@R6  (sec_seq CONCAT, LAST_LAYER)
//
// The sequencer reads each layer's input from the previous layer's ext drain
// region (the DAG skip/reuse edges are just disjoint regions re-read). Sideband
// (per-conv-layer requant via cur_oct, z_out, za; per-concat-input rescale via
// sec_in; eltwise params) is muxed by the FSM's desc_idx — exactly the data the
// Phase-1 compiler will later fold into the descriptor / param store (4.4).
// Guards (total weight swaps, OBUF writes, drain beats) catch control bugs that
// might otherwise yield a coincidentally-correct image. Run from repo root.
//============================================================================
module tb_seq_subgraph import argus_pkg::*; ();
  localparam int N    = 16;
  localparam int K    = 16;
  localparam int PMAX = 128;
  localparam int AW   = $clog2(PMAX);
  localparam int CW   = $clog2(PMAX+1);
  localparam int MAXOC= 64;
  localparam int MAXG = 64;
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
  localparam int REC_BITS = 384;
  localparam int IDXW   = 8;
  // iverilog 10.3 won't bind package params inside task scopes — alias them.
  localparam int ACTW  = ACT_W;
  localparam int BIASW = BIAS_W;
  localparam int MANTW = MANT_W;
  localparam int NWp   = N_W;

  // disjoint external-memory regions (== tb_subgraph)
  localparam int IN0 = 0;     // x0 image          64 words
  localparam int WB1 = 64;    // d0 weight tiles   288
  localparam int WB3 = 352;   // d2 weight tiles   288
  localparam int R1  = 640;   // c1 (32,8,8)       128
  localparam int R2  = 768;   // p2 (32,4,4)       32
  localparam int R3  = 800;   // c3 (16,4,4)       16
  localparam int R4  = 816;   // u4 (16,8,8)       64
  localparam int R5  = 880;   // e5 (16,8,8)       64
  localparam int R6  = 944;   // out (32,8,8)      128

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  // ======================================================================
  // Control signals — DRIVEN BY THE seq FSM (wires).
  // ======================================================================
  wire                dma_start, fill_wb;
  wire [EXT_AW-1:0]   dma_ext_base;
  wire [IAW-1:0]      dma_dst_base;
  wire [LEN_W-1:0]    dma_len;
  wire                wl_prep, wl_swap;
  wire [WB_AW-1:0]    wl_src_base;
  wire                wf_start, wf_mode;
  wire [3:0]          wf_kh, wf_kw, wf_stride, wf_dil;
  wire signed [COORD_W-1:0] wf_pt, wf_pl;
  wire [COORD_W-1:0]  wf_Hin, wf_Win, wf_Hout, wf_Wout;
  wire [IAW-1:0]      wf_icpb;
  wire signed [ACT_W-1:0] wf_pad_value;
  wire                pass_start, first_pass, en;
  wire                ce_drain_go;
  wire [CW-1:0]       ce_n_pos;
  wire [1:0]          se_op;
  wire                se_load, se_first, se_drain_go;
  wire [CW-1:0]       se_n_pos;
  wire [OBAW-1:0]     out_base;
  wire                dr_start;
  wire [EXT_AW-1:0]   dr_ext_base;
  wire [OBAW-1:0]     dr_src_base;
  wire [LEN_W-1:0]    dr_len;
  wire                use_sec;
  wire [11:0]         cur_oct;
  wire                sec_in;
  wire [IDXW-1:0]     desc_idx;
  wire                seq_busy, seq_done;

  // ======================================================================
  // Sideband (TB-driven), muxed by desc_idx / cur_oct / sec_in.
  // ======================================================================
  reg  [N*BIAS_W-1:0] bias_bus;
  reg  [N*MANT_W-1:0] mant_bus;
  reg  [N*N_W-1:0]    n_bus;
  reg  signed [31:0]  z_out;
  reg                 lut_load;
  reg  [7:0]          lut_addr;
  reg  signed [7:0]   lut_data;
  reg  signed [ACT_W-1:0] za;
  reg  signed [31:0]  cc_zin, cc_zout, cc_mant, cc_sh;
  reg  signed [31:0]  ea_za, ea_zb, ea_zo, ea_am, ea_bm, ea_om, ea_ash, ea_bsh, ea_osh;

  // ======================================================================
  // Datapath wires.
  // ======================================================================
  wire                w_load;
  wire [N*K*W_W-1:0]  w_bus;
  wire                wb_re;
  wire [WB_AW-1:0]    wb_raddr;
  wire [DWW-1:0]      wb_rdata;
  wire                col_valid, col_last;
  wire [POSW-1:0]     col_pos;
  wire [N*ACT_W-1:0]  col_vec;
  wire [IAW-1:0]      ib_addr;
  wire [N*ACT_W-1:0]  ib_rdata;
  wire                dma_we;
  wire [IAW-1:0]      dma_waddr;
  wire [N*ACT_W-1:0]  dma_wdata;
  wire                ib_we = dma_we & ~fill_wb;
  wire                wb_we = dma_we &  fill_wb;
  wire                mp_req_valid, mp_req_ready, mp_data_valid, mp_data_ready;
  wire [EXT_AW-1:0]   mp_req_addr;
  wire [LEN_W-1:0]    mp_req_len;
  wire [N*ACT_W-1:0]  mp_data;
  wire                dma_busy, dma_done;

  // conv_engine / sec_engine drain outputs + the use_sec MUX
  wire                ce_drain_valid, se_drain_valid;
  wire [AW-1:0]       ce_drain_pos, se_drain_pos;
  wire [N*ACT_W-1:0]  ce_y_codes, se_y_codes;
  wire                drv_valid = use_sec ? se_drain_valid : ce_drain_valid;
  wire [AW-1:0]       drv_pos   = use_sec ? se_drain_pos   : ce_drain_pos;
  wire [N*ACT_W-1:0]  drv_codes = use_sec ? se_y_codes     : ce_y_codes;

  wire                ob_we, ob_re;
  wire [OBAW-1:0]     ob_waddr, ob_raddr;
  wire [N*ACT_W-1:0]  ob_wdata, ob_rdata;
  wire                dr_busy, dr_done;
  wire                wmp_req_valid, wmp_req_ready, wmp_data_valid, wmp_data_ready;
  wire [EXT_AW-1:0]   wmp_req_addr;
  wire [LEN_W-1:0]    wmp_req_len;
  wire [N*ACT_W-1:0]  wmp_data;
  wire                wl_busy, wl_ready;

  // descriptor stream
  reg  [REC_BITS-1:0] descs [0:7];
  reg  [REC_BITS-1:0] desc_rec;
  always @* desc_rec = descs[desc_idx];

  reg                 seq_start;

  // ======================================================================
  // External memory (full-duplex).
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
    .swap(wl_swap), .wb_re(wb_re), .wb_raddr(wb_raddr), .wb_rdata(wb_rdata),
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
    .en(en), .in_valid(col_valid), .a_vec(col_vec),
    .bias_bus(bias_bus), .mant_bus(mant_bus), .n_bus(n_bus), .z_out(z_out),
    .lut_load(lut_load), .lut_addr(lut_addr), .lut_data(lut_data),
    .drain_go(ce_drain_go), .n_pos(ce_n_pos),
    .drain_valid(ce_drain_valid), .drain_pos(ce_drain_pos), .y_codes(ce_y_codes));

  sec_engine #(.N(N), .PMAX(PMAX), .POSW(POSW)) u_se (
    .clk(clk), .rst_n(rst_n),
    .op(se_op), .load_en(se_load), .first_pass(se_first),
    .col_valid(col_valid), .col_pos(col_pos), .col_vec(col_vec),
    .cc_zin(cc_zin), .cc_zout(cc_zout), .cc_mant(cc_mant), .cc_sh(cc_sh),
    .ea_za(ea_za), .ea_zb(ea_zb), .ea_zo(ea_zo),
    .ea_am(ea_am), .ea_bm(ea_bm), .ea_om(ea_om),
    .ea_ash(ea_ash), .ea_bsh(ea_bsh), .ea_osh(ea_osh),
    .drain_go(se_drain_go), .n_pos(se_n_pos),
    .drain_valid(se_drain_valid), .drain_pos(se_drain_pos), .y_codes(se_y_codes));

  out_stage #(.DW(N*ACT_W), .POS_W(AW), .OBUF_AW(OBAW)) u_os (
    .drain_valid(drv_valid), .drain_pos(drv_pos), .y_codes(drv_codes),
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
  // The Device Under Test: the descriptor-stream sequencer.
  // ======================================================================
  seq #(.N(N), .K(K), .PMAX(PMAX), .IAW(IAW), .COORD_W(COORD_W),
        .EXT_AW(EXT_AW), .LEN_W(LEN_W), .WB_AW(WB_AW), .OBAW(OBAW),
        .REC_BITS(REC_BITS), .IDXW(IDXW)) u_seq (
    .clk(clk), .rst_n(rst_n),
    .start(seq_start), .busy(seq_busy), .all_done(seq_done),
    .desc_idx(desc_idx), .desc_rec(desc_rec),
    .za(za), .use_sec(use_sec), .cur_oct(cur_oct), .sec_in(sec_in),
    .dma_start(dma_start), .dma_busy(dma_busy), .dma_done(dma_done),
    .dma_ext_base(dma_ext_base), .dma_dst_base(dma_dst_base), .dma_len(dma_len),
    .fill_wb(fill_wb),
    .wl_prep(wl_prep), .wl_swap(wl_swap), .wl_ready(wl_ready), .wl_src_base(wl_src_base),
    .wf_start(wf_start), .wf_busy(wf_busy), .wf_mode(wf_mode),
    .wf_kh(wf_kh), .wf_kw(wf_kw), .wf_stride(wf_stride), .wf_dil(wf_dil),
    .wf_pt(wf_pt), .wf_pl(wf_pl), .wf_Hin(wf_Hin), .wf_Win(wf_Win),
    .wf_Hout(wf_Hout), .wf_Wout(wf_Wout), .wf_icpb(wf_icpb), .wf_pad_value(wf_pad_value),
    .pass_start(pass_start), .first_pass(first_pass), .en(en),
    .drain_go(ce_drain_go), .n_pos(ce_n_pos),
    .se_op(se_op), .se_load(se_load), .se_first(se_first), .se_drain_go(se_drain_go),
    .se_n_pos(se_n_pos), .out_base(out_base),
    .dr_start(dr_start), .dr_busy(dr_busy), .dr_done(dr_done),
    .dr_ext_base(dr_ext_base), .dr_src_base(dr_src_base), .dr_len(dr_len));

  // ======================================================================
  // Golden vectors (the SAME files tb_subgraph loads).
  // ======================================================================
  logic [31:0] l1c[0:15], l3c[0:15];
  logic [31:0] l1w[0:MAXG*N*K-1], l3w[0:MAXG*N*K-1];
  logic [31:0] l1bias[0:MAXOC-1], l1mant[0:MAXOC-1], l1n[0:MAXOC-1], l1zout[0:0];
  logic [31:0] l3bias[0:MAXOC-1], l3mant[0:MAXOC-1], l3n[0:MAXOC-1], l3zout[0:0];
  logic [31:0] l2c[0:15], l4c[0:15], l5c[0:15], l6c[0:15], l5p[0:15], l6p[0:15];
  logic [31:0] cy[0:4095];
  logic [31:0] lutv[0:255];

  integer mj;
  // conv per-oc requant select (== run_conv's oc_tile body), layer via desc_idx
  always @* begin
    for (mj = 0; mj < N; mj = mj + 1) begin
      if (desc_idx == 8'd0) begin
        bias_bus[mj*BIASW +: BIASW] = l1bias[cur_oct*16 + mj];
        mant_bus[mj*MANTW +: MANTW] = l1mant[cur_oct*16 + mj];
        n_bus  [mj*NWp   +: NWp]    = l1n  [cur_oct*16 + mj][NWp-1:0];
      end else begin
        bias_bus[mj*BIASW +: BIASW] = l3bias[cur_oct*16 + mj];
        mant_bus[mj*MANTW +: MANTW] = l3mant[cur_oct*16 + mj];
        n_bus  [mj*NWp   +: NWp]    = l3n  [cur_oct*16 + mj][NWp-1:0];
      end
    end
  end
  // z_out / za select by conv layer; concat rescale select by sec_in
  always @* begin
    z_out   = (desc_idx == 8'd0) ? $signed(l1zout[0]) : $signed(l3zout[0]);
    za      = (desc_idx == 8'd0) ? l1c[8][ACT_W-1:0]  : l3c[8][ACT_W-1:0];
    cc_zin  = sec_in ? $signed(l6p[3]) : $signed(l6p[0]);
    cc_mant = sec_in ? $signed(l6p[4]) : $signed(l6p[1]);
    cc_sh   = sec_in ? $signed(l6p[5]) : $signed(l6p[2]);
  end

  // ---- checkers / counters ----
  int errors, oct, p, k, j, g, ng;
  int ob_writes, dr_beats, swaps, wb_writes;
  int expSwaps, expDrain, expWB;
  logic [DWW-1:0] wword, got_word, exp_word;

  always @(posedge clk) if (rst_n && ob_we)  ob_writes = ob_writes + 1;
  always @(posedge clk) if (rst_n && w_load) swaps     = swaps     + 1;
  always @(posedge clk) if (rst_n && wb_we)  wb_writes = wb_writes + 1;
  always @(posedge clk) if (rst_n && wmp_data_valid && wmp_data_ready) dr_beats = dr_beats + 1;

  // pack one 48-byte descriptor (LSB-first, == descriptor.py)
  task pack_desc(
    output reg [REC_BITS-1:0] r,
    input integer op, cin, cout, hin, win, hout, wout,
    input integer kk, strd, pd, als, flg,
    input integer ina, ina2, wa, outa);
    begin
      r = '0;
      r[0   +: 4]  = op[3:0];
      r[4   +: 12] = cin[11:0];
      r[16  +: 12] = cout[11:0];
      r[28  +: 12] = hin[11:0];
      r[40  +: 12] = win[11:0];
      r[52  +: 12] = hout[11:0];
      r[64  +: 12] = wout[11:0];
      r[76  +: 3]  = kk[2:0];
      r[79  +: 2]  = strd[1:0];
      r[81  +: 2]  = pd[1:0];
      r[83  +: 2]  = 2'd1;            // dilation
      r[85  +: 2]  = als[1:0];
      r[111 +: 8]  = flg[7:0];
      r[119 +: 32] = ina[31:0];
      r[151 +: 32] = ina2[31:0];
      r[183 +: 32] = wa[31:0];
      r[215 +: 32] = outa[31:0];
    end
  endtask

  // check a drained [noct,Pv,16] region in ext-mem vs cy[c*Pv+p]
  task check_region(input int outx, input int noct, input int Pv, input string tag);
    begin
      for (oct=0; oct<noct; oct=oct+1)
        for (p=0; p<Pv; p=p+1) begin
          exp_word='0;
          for (j=0; j<N; j=j+1)
            exp_word[j*ACTW +: ACTW] = cy[(oct*16 + j)*Pv + p][ACTW-1:0];
          got_word = u_pump.xmem[outx + oct*Pv + p];
          if (got_word !== exp_word) begin
            errors=errors+1;
            if (errors<=12) $display("  %s oct=%0d p=%0d got=%h exp=%h", tag, oct, p, got_word, exp_word);
          end
        end
    end
  endtask

  initial begin
    errors=0; seq_start=0;
    bias_bus=0; mant_bus=0; n_bus=0; z_out=0; lut_load=0; lut_addr=0; lut_data=0; za=0;
    cc_zin=0; cc_zout=0; cc_mant=0; cc_sh=0;
    ea_za=0; ea_zb=0; ea_zo=0; ea_am=0; ea_bm=0; ea_om=0; ea_ash=0; ea_bsh=0; ea_osh=0;
    ob_writes=0; dr_beats=0; swaps=0; wb_writes=0;
    for (j=0;j<8;j=j+1) descs[j]='0;

    // golden vectors
    $readmemh("dv/unit/vectors/sg_l1_counts.hex", l1c);
    $readmemh("dv/unit/vectors/sg_l1_w.hex",     l1w);
    $readmemh("dv/unit/vectors/sg_l1_bias.hex",  l1bias);
    $readmemh("dv/unit/vectors/sg_l1_mant.hex",  l1mant);
    $readmemh("dv/unit/vectors/sg_l1_n.hex",     l1n);
    $readmemh("dv/unit/vectors/sg_l1_zout.hex",  l1zout);
    $readmemh("dv/unit/vectors/sg_l3_counts.hex", l3c);
    $readmemh("dv/unit/vectors/sg_l3_w.hex",     l3w);
    $readmemh("dv/unit/vectors/sg_l3_bias.hex",  l3bias);
    $readmemh("dv/unit/vectors/sg_l3_mant.hex",  l3mant);
    $readmemh("dv/unit/vectors/sg_l3_n.hex",     l3n);
    $readmemh("dv/unit/vectors/sg_l3_zout.hex",  l3zout);
    $readmemh("dv/unit/vectors/sg_l2_counts.hex", l2c);
    $readmemh("dv/unit/vectors/sg_l4_counts.hex", l4c);
    $readmemh("dv/unit/vectors/sg_l5_counts.hex", l5c);
    $readmemh("dv/unit/vectors/sg_l5_params.hex", l5p);
    $readmemh("dv/unit/vectors/sg_l6_counts.hex", l6c);
    $readmemh("dv/unit/vectors/sg_l6_params.hex", l6p);
    $readmemh("dv/unit/vectors/lut.hex",          lutv);

    // x0 image + packed weights into ext memory (== tb_subgraph)
    $readmemh("dv/unit/vectors/sg_l1_ibuf.hex", u_pump.xmem, IN0);
    ng = l1c[7]*l1c[2];
    for (g=0; g<ng; g=g+1)
      for (k=0; k<K; k=k+1) begin
        wword='0; for (j=0;j<N;j=j+1) wword[j*W_W +: W_W] = l1w[(g*K+k)*N + j][W_W-1:0];
        u_pump.xmem[WB1 + g*NWORDS + k] = wword;
      end
    ng = l3c[7]*l3c[2];
    for (g=0; g<ng; g=g+1)
      for (k=0; k<K; k=k+1) begin
        wword='0; for (j=0;j<N;j=j+1) wword[j*W_W +: W_W] = l3w[(g*K+k)*N + j][W_W-1:0];
        u_pump.xmem[WB3 + g*NWORDS + k] = wword;
      end

    // eltwise / concat-zout sideband (per-layer constant)
    ea_za=$signed(l5p[0]); ea_zb=$signed(l5p[1]); ea_zo=$signed(l5p[2]);
    ea_am=$signed(l5p[3]); ea_bm=$signed(l5p[4]); ea_om=$signed(l5p[5]);
    ea_ash=$signed(l5p[6]); ea_bsh=$signed(l5p[7]); ea_osh=$signed(l5p[8]);
    cc_zout=$signed(l6p[6]);

    // ---- build the 6-descriptor stream (geometry from the count vectors) ----
    //          op cin           cout         hin   win   hout    wout   k st pd al flg  ina  ina2 wa   outa
    pack_desc(descs[0], 0, l1c[1],      l1c[0],      l1c[4],l1c[5],l1c[4],l1c[5], 3,1,1, 1, 0,   IN0, 0,   WB1, R1);
    pack_desc(descs[1], 2, l2c[2]*16,   l2c[2]*16,   l2c[3],l2c[4],l2c[9],l2c[10],2,2,0, 0, 0,   R1,  0,   0,   R2);
    pack_desc(descs[2], 0, l3c[1],      l3c[0],      l3c[4],l3c[5],l3c[4],l3c[5], 3,1,1, 1, 0,   R2,  0,   WB3, R3);
    pack_desc(descs[3], 3, l4c[1]*16,   l4c[1]*16,   l4c[2],l4c[3],l4c[4],l4c[5], 1,1,0, 0, 0,   R3,  0,   0,   R4);
    pack_desc(descs[4], 5, l5c[1]*16,   l5c[1]*16,   l5c[2],l5c[3],l5c[2],l5c[3], 1,1,0, 0, 0,   R4,  R1,  0,   R5);
    pack_desc(descs[5], 4, 16,          l6c[1]*16,   l6c[2],l6c[3],l6c[2],l6c[3], 1,1,0, 0, 8'd1,R5,  R4,  0,   R6);

    expSwaps = l1c[7]*l1c[2] + l3c[7]*l3c[2];          // both convs' weight groups
    expWB    = expSwaps * NWORDS;                        // WBUF words DMA'd (L1+L3)
    expDrain = l1c[7]*l1c[3] + l2c[2]*l2c[0] + l3c[7]*l3c[3]
             + l4c[1]*l4c[0] + l5c[1]*l5c[0] + l6c[1]*l6c[0];

    rst_n=0; @(negedge clk); @(negedge clk); rst_n=1; @(negedge clk);

    // broadcast the LeakyReLU LUT into conv_engine (shared by both convs)
    for (k=0; k<256; k=k+1) begin @(negedge clk); lut_load=1; lut_addr=k[7:0]; lut_data=$signed(lutv[k][7:0]); end
    @(negedge clk); lut_load=0;

    // ---- kick the sequencer for the WHOLE stream and wait ----
    @(negedge clk); seq_start=1; @(negedge clk); seq_start=0;
    while (!seq_done) @(negedge clk);
    @(negedge clk); @(negedge clk);

    // ---- control guards (catch FSM bugs that could still yield a right image) ----
    if (wb_writes != expWB)  begin errors=errors+1; $display("  wb_writes=%0d != %0d", wb_writes, expWB); end
    if (swaps != expSwaps)   begin errors=errors+1; $display("  swaps=%0d != %0d", swaps, expSwaps); end
    if (ob_writes != expDrain) begin errors=errors+1; $display("  ob_writes=%0d != %0d", ob_writes, expDrain); end
    if (dr_beats != expDrain)  begin errors=errors+1; $display("  dr_beats=%0d != %0d", dr_beats, expDrain); end

    // ---- per-layer bit-exact checks vs the oracle ----
    $readmemh("dv/unit/vectors/sg_l1_y.hex", cy); check_region(R1, l1c[7], l1c[3], "L1conv");
    $readmemh("dv/unit/vectors/sg_l2_y.hex", cy); check_region(R2, l2c[2], l2c[0], "L2pool");
    $readmemh("dv/unit/vectors/sg_l3_y.hex", cy); check_region(R3, l3c[7], l3c[3], "L3conv");
    $readmemh("dv/unit/vectors/sg_l4_y.hex", cy); check_region(R4, l4c[1], l4c[0], "L4up2");
    $readmemh("dv/unit/vectors/sg_l5_y.hex", cy); check_region(R5, l5c[1], l5c[0], "L5elt");
    $readmemh("dv/unit/vectors/sg_l6_y.hex", cy); check_region(R6, l6c[1], l6c[0], "L6concat");

    if (errors==0)
      $display("TB tb_seq_subgraph: PASS (seq FSM ran the 6-descriptor stream conv->pool->conv->up2->eltwise(skip+slice)->concat from ONE start pulse; %0d weight swaps, %0d OBUF writes / drain beats, every layer ext->ext bit-exact vs the oracle == tb_subgraph)", swaps, dr_beats);
    else
      $display("TB tb_seq_subgraph: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
