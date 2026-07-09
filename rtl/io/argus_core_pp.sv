//============================================================================
// argus_core_pp.sv — Phase-4 step 4.6: the FULLY-AUTONOMOUS accelerator core.
//
// argus_core (4.5) proved the whole datapath firmware-driven end-to-end, but the
// quant/sec SIDEBAND (per-oc requant, z_out, za, activation LUT, concat/eltwise
// rescale) was still injected by the DV harness. This variant closes that last
// gap: it adds the HARDWARE PARAM STORE so EVERY parameter is fetched from
// external memory per layer, addressed by the descriptor — no harness sideband,
// no software help beyond one firmware GO.
//
//   firmware ─▶ csr ─go─▶ kick_fsm ─ld─▶ desc_loader ─▶ desc_ram ─▶ seq
//                                                                    │ per layer:
//                                  seq ─pp─▶ param_loader ─▶ param_ram ─▶ engines
//                                  seq ─ll─▶ lut_loader  ─▶ act_lut (conv)
//                                  seq ─run─▶ datapath (dma_fill / drain)
//   all four READ masters (desc / param / lut / fill) share ONE io_link read
//   channel through a strictly time-disjoint priority mux (seq sequences them:
//   desc-load once up front, then per layer param-load -> lut-load -> fills).
//
// param_ram presents the conv requant slice combinationally keyed on cur_oct and
// the sec rescale params keyed on sec_in — bit-identical to what the harness used
// to drive — so the proven engines are UNCHANGED; only their sideband sources
// move from core inputs to the param store. seq runs with PARAM_STORE=1.
//============================================================================
module argus_core_pp
  import argus_pkg::*;
#(
  parameter int N        = ARRAY_N,
  parameter int K        = ARRAY_K,
  parameter int PMAX     = 128,
  parameter int IAW      = 12,
  parameter int COORD_W  = 12,
  parameter int EXT_AW   = 16,
  parameter int LEN_W    = 16,
  parameter int WB_AW    = 11,
  parameter int OBAW     = 10,
  parameter int REC_BITS = 384,
  parameter int IDXW     = 8,
  parameter int FLIT_W   = 16,
  parameter int MAXPOS   = 256,
  parameter int RD_LAT   = 1,
  parameter int NDESC    = 16,
  parameter int PD32     = 1024,             // param_ram i32 capacity
  parameter int DW       = N*ACT_W           // io_link / desc / param word width (128)
)(
  input  logic clk,
  input  logic rst_n,
  // ======== firmware (PicoRV32) native memory bus ========
  input  logic        mem_valid,
  input  logic [31:0] mem_addr,
  input  logic [31:0] mem_wdata,
  input  logic [3:0]  mem_wstrb,
  output logic        mem_ready,
  output logic [31:0] mem_rdata,
  // ======== off-chip narrow link (to the device model / FPGA+PSRAM) ========
  output logic              o_valid,
  output logic [FLIT_W-1:0] o_data,
  input  logic              i_ready,
  input  logic              i_valid,
  input  logic [FLIT_W-1:0] i_data,
  output logic              o_ready,
  // ======== debug / observability selects (no sideband INPUTS — autonomous) ===
  output logic [IDXW-1:0]   desc_idx,
  output logic [11:0]       cur_oct,
  output logic              sec_in,
  output logic              use_sec,
  output logic              busy,
  output logic              done
);
  localparam int CW   = $clog2(PMAX+1);
  localparam int AW   = $clog2(PMAX);
  localparam int POSW = $clog2(MAXPOS);
  localparam int NW   = REC_BITS / DW;
  localparam int WAW  = $clog2(NDESC*NW);
  localparam int PWAW = $clog2(PD32 / (DW/32));   // param_ram DW-word addr width

  // ------------------------------------------------------------------------
  // Control plane nets
  // ------------------------------------------------------------------------
  wire                go, done_set, kick_busy;
  wire                ld_start, ld_done, ld_busy;
  wire                seq_start, seq_busy, seq_done;
  wire [EXT_AW-1:0]   desc_base;
  wire [IDXW-1:0]     desc_count;
  wire signed [ACT_W-1:0] csr_za;            // CSR ZA — vestigial (za now from param store)
  wire [REC_BITS-1:0] desc_rec;
  wire                link_busy;
  // desc_ram write port (from desc loader)
  wire                dram_we;
  wire [WAW-1:0]      dram_waddr;
  wire [DW-1:0]       dram_wdata;

  assign busy = seq_busy | ld_busy;
  assign done = done_set;

  csr #(.EXT_AW(EXT_AW), .IDXW(IDXW)) u_csr (
    .clk(clk), .rst_n(rst_n),
    .mem_valid(mem_valid), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
    .mem_wstrb(mem_wstrb), .mem_ready(mem_ready), .mem_rdata(mem_rdata),
    .go(go), .desc_base(desc_base), .desc_count(desc_count), .za(csr_za),
    .busy_in(kick_busy), .ld_busy(ld_busy), .seq_busy(seq_busy),
    .link_busy(link_busy), .done_set(done_set));

  kick_fsm u_kick (
    .clk(clk), .rst_n(rst_n), .go(go),
    .ld_start(ld_start), .ld_done(ld_done),
    .seq_start(seq_start), .seq_done(seq_done),
    .busy(kick_busy), .done_set(done_set));

  // ------------------------------------------------------------------------
  // Param-store loader command/status nets (driven by seq, PARAM_STORE=1)
  // ------------------------------------------------------------------------
  wire              pp_start, pp_done, pp_busy;
  wire [EXT_AW-1:0] pp_base;
  wire [LEN_W-1:0]  pp_len;
  wire              ll_start, ll_done, ll_busy;
  wire [EXT_AW-1:0] ll_base;

  // ------------------------------------------------------------------------
  // io_link READ channel: four time-disjoint masters
  //   desc_loader (ld) > param_loader (pp) > lut_loader (ll) > dma_fill (df)
  // seq runs them strictly in sequence (load all descriptors once, then per
  // layer: param-load, lut-load, then the datapath fills), so the priority mux
  // never sees real contention.
  // ------------------------------------------------------------------------
  wire              ld_rrv, ld_rrr, ld_rdv, ld_rdr;  wire [EXT_AW-1:0] ld_rra; wire [LEN_W-1:0] ld_rrl;
  wire              pp_rrv, pp_rrr, pp_rdv, pp_rdr;  wire [EXT_AW-1:0] pp_rra; wire [LEN_W-1:0] pp_rrl;
  wire              ll_rrv, ll_rrr, ll_rdv, ll_rdr;  wire [EXT_AW-1:0] ll_rra; wire [LEN_W-1:0] ll_rrl;
  wire              df_rrv, df_rrr, df_rdv, df_rdr;  wire [EXT_AW-1:0] df_rra; wire [LEN_W-1:0] df_rrl;
  // arbitrated link read channel
  wire              lnk_rrv, lnk_rrr, lnk_rdv, lnk_rdr;
  wire [EXT_AW-1:0] lnk_rra;
  wire [LEN_W-1:0]  lnk_rrl;
  wire [DW-1:0]     lnk_rd;

  wire sel_ld = ld_busy;
  wire sel_pp = pp_busy & ~ld_busy;
  wire sel_ll = ll_busy & ~ld_busy & ~pp_busy;
  wire sel_df = ~ld_busy & ~pp_busy & ~ll_busy;

  assign lnk_rrv = sel_ld ? ld_rrv : sel_pp ? pp_rrv : sel_ll ? ll_rrv : df_rrv;
  assign lnk_rra = sel_ld ? ld_rra : sel_pp ? pp_rra : sel_ll ? ll_rra : df_rra;
  assign lnk_rrl = sel_ld ? ld_rrl : sel_pp ? pp_rrl : sel_ll ? ll_rrl : df_rrl;
  assign lnk_rdr = sel_ld ? ld_rdr : sel_pp ? pp_rdr : sel_ll ? ll_rdr : df_rdr;
  // link -> masters (idle masters see ready/valid=0 and stay put)
  assign ld_rrr = sel_ld & lnk_rrr;  assign ld_rdv = sel_ld & lnk_rdv;
  assign pp_rrr = sel_pp & lnk_rrr;  assign pp_rdv = sel_pp & lnk_rdv;
  assign ll_rrr = sel_ll & lnk_rrr;  assign ll_rdv = sel_ll & lnk_rdv;
  assign df_rrr = sel_df & lnk_rrr;  assign df_rdv = sel_df & lnk_rdv;

  // ------------------------------------------------------------------------
  // Descriptor store
  // ------------------------------------------------------------------------
  desc_loader #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .IDXW(IDXW),
                .REC_BITS(REC_BITS), .NDESC(NDESC)) u_ld (
    .clk(clk), .rst_n(rst_n),
    .ld_start(ld_start), .base(desc_base), .count(desc_count),
    .ld_busy(ld_busy), .ld_done(ld_done),
    .rd_req_valid(ld_rrv), .rd_req_ready(ld_rrr),
    .rd_req_addr(ld_rra), .rd_req_len(ld_rrl),
    .rd_data_valid(ld_rdv), .rd_data_ready(ld_rdr), .rd_data(lnk_rd),
    .we(dram_we), .waddr(dram_waddr), .wdata(dram_wdata));

  desc_ram #(.DW(DW), .REC_BITS(REC_BITS), .NDESC(NDESC), .IDXW(IDXW)) u_dram (
    .clk(clk),
    .we(dram_we), .waddr(dram_waddr), .wdata(dram_wdata),
    .raddr(desc_idx), .rrec(desc_rec));

  // ------------------------------------------------------------------------
  // Param store (per-layer quant/sec block) + activation-LUT loader
  // ------------------------------------------------------------------------
  wire             pram_we;
  wire [PWAW-1:0]  pram_waddr;
  wire [DW-1:0]    pram_wdata;
  // param_ram combinational sideband outputs
  wire signed [ACT_W-1:0] ps_za;
  wire signed [31:0]      ps_z_out;
  wire [N*BIAS_W-1:0]     ps_bias;
  wire [N*MANT_W-1:0]     ps_mant;
  wire [N*N_W-1:0]        ps_n;
  wire signed [31:0]      ps_cc_zin, ps_cc_zout, ps_cc_mant, ps_cc_sh;
  wire signed [31:0]      ps_ea_za, ps_ea_zb, ps_ea_zo, ps_ea_am, ps_ea_bm, ps_ea_om,
                          ps_ea_ash, ps_ea_bsh, ps_ea_osh;
  // act_lut broadcast load (from lut_loader)
  wire             lut_load;
  wire [7:0]       lut_addr;
  wire signed [7:0] lut_data;

  param_loader #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .PD32(PD32)) u_pl (
    .clk(clk), .rst_n(rst_n),
    .pp_start(pp_start), .base(pp_base), .nwords(pp_len),
    .pp_busy(pp_busy), .pp_done(pp_done),
    .rd_req_valid(pp_rrv), .rd_req_ready(pp_rrr),
    .rd_req_addr(pp_rra), .rd_req_len(pp_rrl),
    .rd_data_valid(pp_rdv), .rd_data_ready(pp_rdr), .rd_data(lnk_rd),
    .we(pram_we), .waddr(pram_waddr), .wdata(pram_wdata));

  param_ram #(.DW(DW), .N(N), .PD32(PD32)) u_pram (
    .clk(clk),
    .we(pram_we), .waddr(pram_waddr), .wdata(pram_wdata),
    .cur_oct(cur_oct), .sec_in(sec_in),
    .z_out(ps_z_out), .za(ps_za),
    .bias_bus(ps_bias), .mant_bus(ps_mant), .n_bus(ps_n),
    .cc_zin(ps_cc_zin), .cc_zout(ps_cc_zout), .cc_mant(ps_cc_mant), .cc_sh(ps_cc_sh),
    .ea_za(ps_ea_za), .ea_zb(ps_ea_zb), .ea_zo(ps_ea_zo),
    .ea_am(ps_ea_am), .ea_bm(ps_ea_bm), .ea_om(ps_ea_om),
    .ea_ash(ps_ea_ash), .ea_bsh(ps_ea_bsh), .ea_osh(ps_ea_osh));

  lut_loader #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W)) u_ll (
    .clk(clk), .rst_n(rst_n),
    .ll_start(ll_start), .base(ll_base),
    .ll_busy(ll_busy), .ll_done(ll_done),
    .rd_req_valid(ll_rrv), .rd_req_ready(ll_rrr),
    .rd_req_addr(ll_rra), .rd_req_len(ll_rrl),
    .rd_data_valid(ll_rdv), .rd_data_ready(ll_rdr), .rd_data(lnk_rd),
    .lut_load(lut_load), .lut_addr(lut_addr), .lut_data(lut_data));

  // ------------------------------------------------------------------------
  // Datapath nets
  // ------------------------------------------------------------------------
  wire                dma_start, dma_busy, dma_done, fill_wb;
  wire [EXT_AW-1:0]   dma_ext_base;
  wire [IAW-1:0]      dma_dst_base, dma_waddr;
  wire [LEN_W-1:0]    dma_len;
  wire                dma_we;
  wire [DW-1:0]       dma_wdata;
  wire                ib_we = dma_we & ~fill_wb;
  wire                wb_we = dma_we &  fill_wb;
  wire [IAW-1:0]      ib_addr;
  wire [DW-1:0]       ib_rdata;
  wire                wb_re;
  wire [WB_AW-1:0]    wb_raddr;
  wire [DW-1:0]       wb_rdata;
  wire                wl_prep, wl_swap, wl_busy, wl_ready;
  wire [WB_AW-1:0]    wl_src_base;
  wire                w_load;
  wire [N*K*W_W-1:0]  w_bus;
  wire                wf_start, wf_busy, wf_mode;
  wire [3:0]          wf_kh, wf_kw, wf_stride, wf_dil;
  wire signed [COORD_W-1:0] wf_pt, wf_pl;
  wire [COORD_W-1:0]  wf_Hin, wf_Win, wf_Hout, wf_Wout;
  wire [IAW-1:0]      wf_icpb;
  wire signed [ACT_W-1:0] wf_pad;
  wire                col_valid, col_last;
  wire [POSW-1:0]     col_pos;
  wire [DW-1:0]       col_vec;
  wire                pass_start, first_pass, en;
  wire                ce_drain_go, ce_drain_valid;
  wire [CW-1:0]       ce_n_pos;
  wire [AW-1:0]       ce_drain_pos;
  wire [DW-1:0]       ce_y_codes;
  wire [1:0]          se_op;
  wire                se_load, se_first, se_drain_go, se_drain_valid;
  wire [CW-1:0]       se_n_pos;
  wire [AW-1:0]       se_drain_pos;
  wire [DW-1:0]       se_y_codes;
  wire                drv_valid = use_sec ? se_drain_valid : ce_drain_valid;
  wire [AW-1:0]       drv_pos   = use_sec ? se_drain_pos   : ce_drain_pos;
  wire [DW-1:0]       drv_codes = use_sec ? se_y_codes     : ce_y_codes;
  wire [OBAW-1:0]     out_base;
  wire                ob_we, ob_re;
  wire [OBAW-1:0]     ob_waddr, ob_raddr;
  wire [DW-1:0]       ob_wdata, ob_rdata;
  wire                dr_start, dr_busy, dr_done;
  wire [EXT_AW-1:0]   dr_ext_base;
  wire [OBAW-1:0]     dr_src_base;
  wire [LEN_W-1:0]    dr_len;
  // link write channel (drain only)
  wire              wr_rrv, wr_rrr, wr_rdv, wr_rdr;
  wire [EXT_AW-1:0] wr_rra;
  wire [LEN_W-1:0]  wr_rrl;
  wire [DW-1:0]     wr_wd;

  // ------------------------------------------------------------------------
  // The sequencer (real), now with the param-store loader hooks (PARAM_STORE=1)
  // ------------------------------------------------------------------------
  seq #(.N(N), .K(K), .PMAX(PMAX), .IAW(IAW), .COORD_W(COORD_W),
        .EXT_AW(EXT_AW), .LEN_W(LEN_W), .WB_AW(WB_AW), .OBAW(OBAW),
        .REC_BITS(REC_BITS), .IDXW(IDXW), .PARAM_STORE(1)) u_seq (
    .clk(clk), .rst_n(rst_n),
    .start(seq_start), .busy(seq_busy), .all_done(seq_done),
    .desc_idx(desc_idx), .desc_rec(desc_rec), .za(ps_za),
    .use_sec(use_sec), .cur_oct(cur_oct), .sec_in(sec_in),
    .pp_start(pp_start), .pp_base(pp_base), .pp_len(pp_len), .pp_done(pp_done),
    .ll_start(ll_start), .ll_base(ll_base), .ll_done(ll_done),
    .dma_start(dma_start), .dma_busy(dma_busy), .dma_done(dma_done),
    .dma_ext_base(dma_ext_base), .dma_dst_base(dma_dst_base), .dma_len(dma_len),
    .fill_wb(fill_wb),
    .wl_prep(wl_prep), .wl_swap(wl_swap), .wl_ready(wl_ready), .wl_src_base(wl_src_base),
    .wf_start(wf_start), .wf_busy(wf_busy), .wf_mode(wf_mode),
    .wf_kh(wf_kh), .wf_kw(wf_kw), .wf_stride(wf_stride), .wf_dil(wf_dil),
    .wf_pt(wf_pt), .wf_pl(wf_pl), .wf_Hin(wf_Hin), .wf_Win(wf_Win),
    .wf_Hout(wf_Hout), .wf_Wout(wf_Wout), .wf_icpb(wf_icpb), .wf_pad_value(wf_pad),
    .pass_start(pass_start), .first_pass(first_pass), .en(en),
    .drain_go(ce_drain_go), .n_pos(ce_n_pos),
    .se_op(se_op), .se_load(se_load), .se_first(se_first),
    .se_drain_go(se_drain_go), .se_n_pos(se_n_pos),
    .out_base(out_base),
    .dr_start(dr_start), .dr_busy(dr_busy), .dr_done(dr_done),
    .dr_ext_base(dr_ext_base), .dr_src_base(dr_src_base), .dr_len(dr_len));

  // ------------------------------------------------------------------------
  // Datapath instances (== argus_core / tb_seq_subgraph; sideband from param store)
  // ------------------------------------------------------------------------
  dma_fill #(.DW(DW), .EXT_AW(EXT_AW), .DST_AW(IAW), .LEN_W(LEN_W)) u_dma (
    .clk(clk), .rst_n(rst_n),
    .start(dma_start), .ext_base(dma_ext_base), .dst_base(dma_dst_base), .len(dma_len),
    .busy(dma_busy), .done(dma_done),
    .rd_req_valid(df_rrv), .rd_req_ready(df_rrr),
    .rd_req_addr(df_rra), .rd_req_len(df_rrl),
    .rd_data_valid(df_rdv), .rd_data_ready(df_rdr), .rd_data(lnk_rd),
    .dst_we(dma_we), .dst_waddr(dma_waddr), .dst_wdata(dma_wdata));

  sram_sp #(.DW(DW), .AW(IAW), .RD_LAT(RD_LAT)) u_ib (
    .clk(clk), .we(ib_we), .waddr(dma_waddr), .wdata(dma_wdata),
    .re(1'b1), .raddr(ib_addr), .rdata(ib_rdata));

  sram_sp #(.DW(DW), .AW(WB_AW), .RD_LAT(RD_LAT)) u_wb (
    .clk(clk), .we(wb_we), .waddr(dma_waddr[WB_AW-1:0]), .wdata(dma_wdata),
    .re(wb_re), .raddr(wb_raddr), .rdata(wb_rdata));

  wbuf_loader #(.N(N), .K(K), .DW(DW), .WB_AW(WB_AW), .RD_LAT(RD_LAT)) u_wl (
    .clk(clk), .rst_n(rst_n),
    .prep(wl_prep), .src_base(wl_src_base), .prep_busy(wl_busy), .shadow_ready(wl_ready),
    .swap(wl_swap), .wb_re(wb_re), .wb_raddr(wb_raddr), .wb_rdata(wb_rdata),
    .w_load(w_load), .w_bus(w_bus));

  winform #(.NLANES(N), .IAW(IAW), .COORD_W(COORD_W), .MAXPOS(MAXPOS), .RD_LAT(RD_LAT)) u_wf (
    .clk(clk), .rst_n(rst_n), .start(wf_start), .busy(wf_busy),
    .mode(wf_mode), .kh(wf_kh), .kw(wf_kw), .stride(wf_stride), .dil(wf_dil),
    .pt(wf_pt), .pl(wf_pl), .Hin(wf_Hin), .Win(wf_Win), .Hout(wf_Hout), .Wout(wf_Wout),
    .ic_plane_base(wf_icpb), .pad_value(wf_pad),
    .ib_addr(ib_addr), .ib_rdata(ib_rdata),
    .col_valid(col_valid), .col_pos(col_pos), .col_last(col_last), .col_vec(col_vec));

  conv_engine #(.N(N), .K(K), .PMAX(PMAX)) u_ce (
    .clk(clk), .rst_n(rst_n),
    .pass_start(pass_start), .first_pass(first_pass),
    .w_load(w_load), .w_bus(w_bus),
    .en(en), .in_valid(col_valid), .a_vec(col_vec),
    .bias_bus(ps_bias), .mant_bus(ps_mant), .n_bus(ps_n), .z_out(ps_z_out),
    .lut_load(lut_load), .lut_addr(lut_addr), .lut_data(lut_data),
    .drain_go(ce_drain_go), .n_pos(ce_n_pos),
    .drain_valid(ce_drain_valid), .drain_pos(ce_drain_pos), .y_codes(ce_y_codes));

  sec_engine #(.N(N), .PMAX(PMAX), .POSW(POSW)) u_se (
    .clk(clk), .rst_n(rst_n),
    .op(se_op), .load_en(se_load), .first_pass(se_first),
    .col_valid(col_valid), .col_pos(col_pos), .col_vec(col_vec),
    .cc_zin(ps_cc_zin), .cc_zout(ps_cc_zout), .cc_mant(ps_cc_mant), .cc_sh(ps_cc_sh),
    .ea_za(ps_ea_za), .ea_zb(ps_ea_zb), .ea_zo(ps_ea_zo),
    .ea_am(ps_ea_am), .ea_bm(ps_ea_bm), .ea_om(ps_ea_om),
    .ea_ash(ps_ea_ash), .ea_bsh(ps_ea_bsh), .ea_osh(ps_ea_osh),
    .drain_go(se_drain_go), .n_pos(se_n_pos),
    .drain_valid(se_drain_valid), .drain_pos(se_drain_pos), .y_codes(se_y_codes));

  out_stage #(.DW(DW), .POS_W(AW), .OBUF_AW(OBAW)) u_os (
    .drain_valid(drv_valid), .drain_pos(drv_pos), .y_codes(drv_codes),
    .out_base(out_base),
    .obuf_we(ob_we), .obuf_waddr(ob_waddr), .obuf_wdata(ob_wdata));

  sram_sp #(.DW(DW), .AW(OBAW), .RD_LAT(RD_LAT)) u_ob (
    .clk(clk), .we(ob_we), .waddr(ob_waddr), .wdata(ob_wdata),
    .re(ob_re), .raddr(ob_raddr), .rdata(ob_rdata));

  dma_drain #(.DW(DW), .EXT_AW(EXT_AW), .SRC_AW(OBAW), .LEN_W(LEN_W), .RD_LAT(RD_LAT)) u_dr (
    .clk(clk), .rst_n(rst_n),
    .start(dr_start), .ext_base(dr_ext_base), .src_base(dr_src_base), .len(dr_len),
    .busy(dr_busy), .done(dr_done),
    .src_re(ob_re), .src_raddr(ob_raddr), .src_rdata(ob_rdata),
    .wr_req_valid(wr_rrv), .wr_req_ready(wr_rrr),
    .wr_req_addr(wr_rra), .wr_req_len(wr_rrl),
    .wr_data_valid(wr_rdv), .wr_data_ready(wr_rdr), .wr_data(wr_wd));

  // ------------------------------------------------------------------------
  // io_link: arbitrated READ channel + the drain WRITE channel -> narrow pins.
  // ------------------------------------------------------------------------
  io_link #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .FLIT_W(FLIT_W)) u_link (
    .clk(clk), .rst_n(rst_n), .busy(link_busy),
    .rd_req_valid(lnk_rrv), .rd_req_ready(lnk_rrr),
    .rd_req_addr(lnk_rra), .rd_req_len(lnk_rrl),
    .rd_data_valid(lnk_rdv), .rd_data_ready(lnk_rdr), .rd_data(lnk_rd),
    .wr_req_valid(wr_rrv), .wr_req_ready(wr_rrr),
    .wr_req_addr(wr_rra), .wr_req_len(wr_rrl),
    .wr_data_valid(wr_rdv), .wr_data_ready(wr_rdr), .wr_data(wr_wd),
    .o_valid(o_valid), .o_data(o_data), .i_ready(i_ready),
    .i_valid(i_valid), .i_data(i_data), .o_ready(o_ready));

  // csr_za is vestigial in the param-store world (za comes from each layer's
  // param block). Keep it wired for the firmware contract; mark it consumed.
  wire _unused_ok = &{1'b1, csr_za, col_last, wl_busy};
endmodule
