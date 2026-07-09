//============================================================================
// argus_ctrl.sv — Phase-4 step 4.4b: the control plane of the accelerator.
//
// Ties the firmware-facing control surface to the sequencer:
//
//   PicoRV32 ── native bus ──▶ csr ──go──▶ kick_fsm ─┬─ld_start─▶ desc_loader ─▶ desc_ram
//                                                     │              │ (io_link READ)
//                                                     └─seq_start─▶ seq ──desc_idx──▶ desc_ram
//                                                                    │              └─desc_rec
//                                                                    └─ datapath control (exposed)
//
// What this module OWNS (and this step verifies): the CSR register block, the
// run-orchestration FSM, the descriptor loader, and the descriptor store, wired
// to the real `seq`. The descriptor load rides the generic io_link READ channel
// exposed at the top (the same channel the datapath's dma_fill uses — an arbiter
// between the two is the Phase-4.5 SoC-integration concern; here the loader owns
// it and seq's dma_*/wf_*/engine/dr_* datapath ports are passed straight through
// to be connected to the Phase-3 datapath at 4.5).
//
// Lint target: this proves the control surface composes with `seq` bit-for-bit
// at the port level. End-to-end datapath simulation is tb_seq_* + step 4.5.
//============================================================================
module argus_ctrl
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
  parameter int DW       = N*ACT_W,          // io_link / desc word width (128)
  parameter int NDESC    = 16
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
  // ======== io_link READ channel (descriptor load) ========
  output logic                rd_req_valid,
  input  logic                rd_req_ready,
  output logic [EXT_AW-1:0]   rd_req_addr,
  output logic [LEN_W-1:0]    rd_req_len,
  input  logic                rd_data_valid,
  output logic                rd_data_ready,
  input  logic [DW-1:0]       rd_data,
  input  logic                link_busy,     // io_link.busy (status visibility)
  // ======== seq datapath control (to the Phase-3 datapath @ 4.5) ========
  output logic                use_sec,
  output logic [11:0]         cur_oct,
  output logic                sec_in,
  // DMA fill (shared)
  output logic                dma_start,
  input  logic                dma_busy,
  input  logic                dma_done,
  output logic [EXT_AW-1:0]   dma_ext_base,
  output logic [IAW-1:0]      dma_dst_base,
  output logic [LEN_W-1:0]    dma_len,
  output logic                fill_wb,
  // weight double-buffer loader (conv only)
  output logic                wl_prep,
  output logic                wl_swap,
  input  logic                wl_ready,
  output logic [WB_AW-1:0]    wl_src_base,
  // winform sweep (shared)
  output logic                wf_start,
  input  logic                wf_busy,
  output logic                wf_mode,
  output logic [3:0]          wf_kh,
  output logic [3:0]          wf_kw,
  output logic [3:0]          wf_stride,
  output logic [3:0]          wf_dil,
  output logic signed [COORD_W-1:0] wf_pt,
  output logic signed [COORD_W-1:0] wf_pl,
  output logic [COORD_W-1:0]  wf_Hin,
  output logic [COORD_W-1:0]  wf_Win,
  output logic [COORD_W-1:0]  wf_Hout,
  output logic [COORD_W-1:0]  wf_Wout,
  output logic [IAW-1:0]      wf_icpb,
  output logic signed [ACT_W-1:0] wf_pad_value,
  // conv_engine (conv only)
  output logic                pass_start,
  output logic                first_pass,
  output logic                en,
  output logic                drain_go,
  output logic [$clog2(PMAX+1)-1:0] n_pos,
  // sec_engine (sec only)
  output logic [1:0]          se_op,
  output logic                se_load,
  output logic                se_first,
  output logic                se_drain_go,
  output logic [$clog2(PMAX+1)-1:0] se_n_pos,
  // out_stage (shared)
  output logic [OBAW-1:0]     out_base,
  // DMA drain (shared)
  output logic                dr_start,
  input  logic                dr_busy,
  input  logic                dr_done,
  output logic [EXT_AW-1:0]   dr_ext_base,
  output logic [OBAW-1:0]     dr_src_base,
  output logic [LEN_W-1:0]    dr_len
);
  localparam int NW  = REC_BITS / DW;
  localparam int WAW = $clog2(NDESC*NW);

  // ---- control-surface nets ----
  wire                  go, kick_busy, done_set;
  wire                  ld_start, ld_done, ld_busy;
  wire                  seq_start, seq_done, seq_busy;
  wire [EXT_AW-1:0]     desc_base;
  wire [IDXW-1:0]       desc_count;
  wire signed [ACT_W-1:0] za;
  wire [IDXW-1:0]       desc_idx;
  wire [REC_BITS-1:0]   desc_rec;
  wire                  dr_we;
  wire [WAW-1:0]        dr_waddr;
  wire [DW-1:0]         dr_wdata;

  // ---- CSR (firmware bus) ----
  csr #(.EXT_AW(EXT_AW), .IDXW(IDXW)) u_csr (
    .clk(clk), .rst_n(rst_n),
    .mem_valid(mem_valid), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
    .mem_wstrb(mem_wstrb), .mem_ready(mem_ready), .mem_rdata(mem_rdata),
    .go(go), .desc_base(desc_base), .desc_count(desc_count), .za(za),
    .busy_in(kick_busy), .ld_busy(ld_busy), .seq_busy(seq_busy),
    .link_busy(link_busy), .done_set(done_set));

  // ---- run orchestration ----
  kick_fsm u_kick (
    .clk(clk), .rst_n(rst_n), .go(go),
    .ld_start(ld_start), .ld_done(ld_done),
    .seq_start(seq_start), .seq_done(seq_done),
    .busy(kick_busy), .done_set(done_set));

  // ---- descriptor loader (io_link READ -> desc_ram) ----
  desc_loader #(.DW(DW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .IDXW(IDXW),
                .REC_BITS(REC_BITS), .NDESC(NDESC)) u_ld (
    .clk(clk), .rst_n(rst_n),
    .ld_start(ld_start), .base(desc_base), .count(desc_count),
    .ld_busy(ld_busy), .ld_done(ld_done),
    .rd_req_valid(rd_req_valid), .rd_req_ready(rd_req_ready),
    .rd_req_addr(rd_req_addr), .rd_req_len(rd_req_len),
    .rd_data_valid(rd_data_valid), .rd_data_ready(rd_data_ready), .rd_data(rd_data),
    .we(dr_we), .waddr(dr_waddr), .wdata(dr_wdata));

  // ---- descriptor store ----
  desc_ram #(.DW(DW), .REC_BITS(REC_BITS), .NDESC(NDESC), .IDXW(IDXW)) u_dram (
    .clk(clk),
    .we(dr_we), .waddr(dr_waddr), .wdata(dr_wdata),
    .raddr(desc_idx), .rrec(desc_rec));

  // ---- the sequencer (real) ----
  // param-store loader ports unused here (PARAM_STORE=0) — tie off for clean lint
  wire              pp_start_nc, ll_start_nc;
  wire [EXT_AW-1:0] pp_base_nc, ll_base_nc;
  wire [LEN_W-1:0]  pp_len_nc;
  seq #(.N(N), .K(K), .PMAX(PMAX), .IAW(IAW), .COORD_W(COORD_W),
        .EXT_AW(EXT_AW), .LEN_W(LEN_W), .WB_AW(WB_AW), .OBAW(OBAW),
        .REC_BITS(REC_BITS), .IDXW(IDXW)) u_seq (
    .clk(clk), .rst_n(rst_n),
    .start(seq_start), .busy(seq_busy), .all_done(seq_done),
    .desc_idx(desc_idx), .desc_rec(desc_rec), .za(za),
    .use_sec(use_sec), .cur_oct(cur_oct), .sec_in(sec_in),
    .pp_start(pp_start_nc), .pp_base(pp_base_nc), .pp_len(pp_len_nc), .pp_done(1'b0),
    .ll_start(ll_start_nc), .ll_base(ll_base_nc), .ll_done(1'b0),
    .dma_start(dma_start), .dma_busy(dma_busy), .dma_done(dma_done),
    .dma_ext_base(dma_ext_base), .dma_dst_base(dma_dst_base), .dma_len(dma_len),
    .fill_wb(fill_wb),
    .wl_prep(wl_prep), .wl_swap(wl_swap), .wl_ready(wl_ready), .wl_src_base(wl_src_base),
    .wf_start(wf_start), .wf_busy(wf_busy), .wf_mode(wf_mode),
    .wf_kh(wf_kh), .wf_kw(wf_kw), .wf_stride(wf_stride), .wf_dil(wf_dil),
    .wf_pt(wf_pt), .wf_pl(wf_pl), .wf_Hin(wf_Hin), .wf_Win(wf_Win),
    .wf_Hout(wf_Hout), .wf_Wout(wf_Wout), .wf_icpb(wf_icpb), .wf_pad_value(wf_pad_value),
    .pass_start(pass_start), .first_pass(first_pass), .en(en),
    .drain_go(drain_go), .n_pos(n_pos),
    .se_op(se_op), .se_load(se_load), .se_first(se_first),
    .se_drain_go(se_drain_go), .se_n_pos(se_n_pos),
    .out_base(out_base),
    .dr_start(dr_start), .dr_busy(dr_busy), .dr_done(dr_done),
    .dr_ext_base(dr_ext_base), .dr_src_base(dr_src_base), .dr_len(dr_len));
endmodule
