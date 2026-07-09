//============================================================================
// seq.sv — Phase-4 step 4.2: the descriptor-STREAM sequencer (doc 09).
//
// The top-level network sequencer: it walks a stream of descriptor records and
// drives the Phase-3 datapath to run a whole (heterogeneous) subgraph, layer by
// layer, with no per-layer help from software. It is the RTL form of
// tb_subgraph's initial block (the run_conv/run_pool/run_up2/run_elt/run_concat
// task chain + the use_sec drain MUX).
//
// Structure — compose, don't rewrite:
//   * conv_seq  (4.1, UNCHANGED) runs CONV layers.
//   * sec_seq   (4.2) runs MAXPOOL/UPSAMPLE/CONCAT/ELTADD layers.
//   * this FSM fetches descriptor i, decodes its op, pulses the matching
//     sub-sequencer's start, waits its done, and advances — until a record with
//     the LAST_LAYER flag set. Only ONE sub is active at a time, so the shared
//     datapath control (dma_fill, winform, out_stage, dma_drain) is a simple
//     2:1 MUX on `cur_is_sec`; conv-only (wbuf/conv_engine) and sec-only
//     (sec_engine) controls pass straight through from their owner. `use_sec`
//     (= cur_is_sec) also drives the engine->out_stage drain MUX in the TB.
//
// Descriptors are presented combinationally by the harness: the FSM drives
// `desc_idx` and reads `desc_rec` = descriptor[desc_idx] (a small descriptor RAM
// in the TB now; the GPIO/firmware backend that streams them from main memory is
// step 4.4). Quant/sec sideband (za, z_out, LUT, per-oc requant, concat/eltwise
// params) is supplied around the FSM exactly as in 4.1; cur_oct (conv) and
// sec_in (concat) are exported so the harness can mux the right per-tile params.
//============================================================================
module seq
  import argus_pkg::*;
#(
  parameter int N       = ARRAY_N,
  parameter int K       = ARRAY_K,
  parameter int PMAX    = 128,
  parameter int IAW     = 12,
  parameter int COORD_W = 12,
  parameter int EXT_AW  = 16,
  parameter int LEN_W   = 16,
  parameter int WB_AW   = 11,
  parameter int OBAW    = 10,
  parameter int REC_BITS= 384,
  parameter int IDXW    = 8,             // descriptor-stream index width
  parameter int PARAM_STORE = 0          // 1 = fetch quant/sec params over io_link (4.6)
)(
  input  logic                    clk,
  input  logic                    rst_n,
  // ---- top command ----
  input  logic                    start,        // pulse: run the whole stream
  output logic                    busy,
  output logic                    all_done,     // 1-cycle pulse when stream done
  // ---- descriptor stream ----
  output logic [IDXW-1:0]         desc_idx,
  input  logic [REC_BITS-1:0]     desc_rec,
  // ---- sideband selects / pad ----
  input  logic signed [ACT_W-1:0] za,           // conv pad value (per-layer sideband)
  output logic                    use_sec,       // engine -> out_stage drain MUX
  output logic [11:0]             cur_oct,       // conv per-oc requant select
  output logic                    sec_in,        // concat per-input param select
  // ---- param-store loaders (PARAM_STORE=1; doc 09 §14) ----
  output logic                    pp_start,      // pulse: load this layer's param block
  output logic [EXT_AW-1:0]       pp_base,       // req_addr (param block word address)
  output logic [LEN_W-1:0]        pp_len,        // DW words in the block
  input  logic                    pp_done,
  output logic                    ll_start,      // pulse: load this layer's activation LUT
  output logic [EXT_AW-1:0]       ll_base,       // lut_addr (table word address)
  input  logic                    ll_done,
  // ---- DMA fill (shared) ----
  output logic                    dma_start,
  input  logic                    dma_busy,
  input  logic                    dma_done,
  output logic [EXT_AW-1:0]       dma_ext_base,
  output logic [IAW-1:0]          dma_dst_base,
  output logic [LEN_W-1:0]        dma_len,
  output logic                    fill_wb,
  // ---- weight double-buffer loader (conv only) ----
  output logic                    wl_prep,
  output logic                    wl_swap,
  input  logic                    wl_ready,
  output logic [WB_AW-1:0]        wl_src_base,
  // ---- winform sweep (shared) ----
  output logic                    wf_start,
  input  logic                    wf_busy,
  output logic                    wf_mode,
  output logic [3:0]              wf_kh,
  output logic [3:0]              wf_kw,
  output logic [3:0]              wf_stride,
  output logic [3:0]              wf_dil,
  output logic signed [COORD_W-1:0] wf_pt,
  output logic signed [COORD_W-1:0] wf_pl,
  output logic [COORD_W-1:0]      wf_Hin,
  output logic [COORD_W-1:0]      wf_Win,
  output logic [COORD_W-1:0]      wf_Hout,
  output logic [COORD_W-1:0]      wf_Wout,
  output logic [IAW-1:0]          wf_icpb,
  output logic signed [ACT_W-1:0] wf_pad_value,
  // ---- conv_engine (conv only) ----
  output logic                    pass_start,
  output logic                    first_pass,
  output logic                    en,
  output logic                    drain_go,
  output logic [$clog2(PMAX+1)-1:0] n_pos,
  // ---- sec_engine (sec only) ----
  output logic [1:0]              se_op,
  output logic                    se_load,
  output logic                    se_first,
  output logic                    se_drain_go,
  output logic [$clog2(PMAX+1)-1:0] se_n_pos,
  // ---- out_stage (shared) ----
  output logic [OBAW-1:0]         out_base,
  // ---- DMA drain (shared) ----
  output logic                    dr_start,
  input  logic                    dr_busy,
  input  logic                    dr_done,
  output logic [EXT_AW-1:0]       dr_ext_base,
  output logic [OBAW-1:0]         dr_src_base,
  output logic [LEN_W-1:0]        dr_len
);
  localparam int CW = $clog2(PMAX+1);
  localparam logic [3:0] OPC_CONV = 4'd0;   // descriptor op_e CONV (distinct name to avoid hiding argus_pkg::OP_CONV)

  // ------------------------------------------------------------------------
  // Stream FSM: fetch -> dispatch -> run, until LAST_LAYER.
  // ------------------------------------------------------------------------
  localparam logic [3:0] T_IDLE=4'd0, T_FETCH=4'd1, T_PLD0=4'd2, T_PLD1=4'd3,
                         T_LLD0=4'd4, T_LLD1=4'd5, T_DISP=4'd6, T_RUN=4'd7, T_DONE=4'd8;
  logic [3:0]      tstate;
  logic [IDXW-1:0] idx;
  logic            cur_is_sec;

  wire [3:0] cur_op    = desc_rec[3:0];     // O_OP (bit 0)
  wire       last_layer= desc_rec[111];     // flags bit0 = LAST_LAYER (O_FLG=111)

  // ---- param-store decode (combinational; desc_rec stable while idx held) ----
  // Which layers carry a quant/sec param block, and how many DW words it spans
  // (the FROZEN doc-09 §14 layout): conv = [z_out,za,n_oct,rsvd] + [bias,M0,n]x
  // (n_oct*16) i32 = 4+48*n_oct i32 = 1+12*n_oct DW words; concat = 7 i32 -> 2
  // DW words; eltwise = 9 i32 -> 3 DW words. LUT (256 B = 16 DW words) for conv.
  wire [11:0] cur_cout = desc_rec[16 +: 12];
  wire [31:0] cur_req  = desc_rec[279 +: 32];   // req_addr  -> param block base
  wire [31:0] cur_lut  = desc_rec[311 +: 32];   // lut_addr  -> activation table base
  wire        op_conv   = (cur_op == 4'd0);
  wire        op_concat = (cur_op == 4'd4);
  wire        op_elt    = (cur_op == 4'd5);
  wire        ps_en       = (PARAM_STORE != 0);    // 1-bit enable (avoid 32b LOGAND)
  wire        needs_param = op_conv | op_concat | op_elt;
  wire        needs_lut   = op_conv;
  wire [12:0] cout13   = {1'b0, cur_cout};
  wire [12:0] noct_w   = (cout13 + 13'd15) >> 4;               // ceil(cout/16)
  wire [17:0] conv_words = 18'd1 + 18'd12 * {13'b0, noct_w[4:0]};  // 1 + 12*n_oct
  wire [LEN_W-1:0] pp_len_w =
        op_conv   ? conv_words[LEN_W-1:0] :
        op_concat ? 16'd2 :
        op_elt    ? 16'd3 : 16'd0;

  wire c_start = (tstate == T_DISP) & ~cur_is_sec;
  wire s_start = (tstate == T_DISP) &  cur_is_sec;
  wire c_done, s_done;
  wire c_busy, s_busy;   // sub-sequencer busy (unused at top; seq.busy is the stream-level flag)
  wire sub_done = cur_is_sec ? s_done : c_done;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      tstate <= T_IDLE; idx <= '0; cur_is_sec <= 1'b0;
    end else begin
      case (tstate)
        T_IDLE:  if (start) begin idx <= '0; tstate <= T_FETCH; end
        T_FETCH: begin
                   cur_is_sec <= (cur_op != OPC_CONV);
                   if      (ps_en && needs_param) tstate <= T_PLD0;
                   else if (ps_en && needs_lut)   tstate <= T_LLD0;
                   else                           tstate <= T_DISP;
                 end
        // ---- param-block load (PARAM_STORE), strictly before the datapath ----
        T_PLD0:  tstate <= T_PLD1;                          // pp_start pulse
        T_PLD1:  if (pp_done) tstate <= needs_lut ? T_LLD0 : T_DISP;
        T_LLD0:  tstate <= T_LLD1;                          // ll_start pulse
        T_LLD1:  if (ll_done) tstate <= T_DISP;
        T_DISP:  tstate <= T_RUN;
        T_RUN:   if (sub_done) begin
                   if (last_layer) tstate <= T_DONE;
                   else begin idx <= idx + 1'b1; tstate <= T_FETCH; end
                 end
        T_DONE:  tstate <= T_IDLE;
        default: tstate <= T_IDLE;
      endcase
    end
  end

  assign desc_idx = idx;
  assign busy     = (tstate != T_IDLE);
  assign all_done = (tstate == T_DONE);
  assign use_sec  = cur_is_sec;

  // ---- param-store loader strobes / addresses (inert when PARAM_STORE=0) ----
  assign pp_start = ps_en & (tstate == T_PLD0);
  assign pp_base  = cur_req[EXT_AW-1:0];
  assign pp_len   = pp_len_w;
  assign ll_start = ps_en & (tstate == T_LLD0);
  assign ll_base  = cur_lut[EXT_AW-1:0];

  // ------------------------------------------------------------------------
  // conv_seq — the CONV sub-sequencer (4.1, unchanged).
  // ------------------------------------------------------------------------
  wire                c_dma_start;  wire [EXT_AW-1:0] c_dma_ext_base;
  wire [IAW-1:0]      c_dma_dst_base; wire [LEN_W-1:0] c_dma_len; wire c_fill_wb;
  wire                c_wf_start, c_wf_mode;
  wire [3:0]          c_wf_kh, c_wf_kw, c_wf_stride, c_wf_dil;
  wire signed [COORD_W-1:0] c_wf_pt, c_wf_pl;
  wire [COORD_W-1:0]  c_wf_Hin, c_wf_Win, c_wf_Hout, c_wf_Wout;
  wire [IAW-1:0]      c_wf_icpb; wire signed [ACT_W-1:0] c_wf_pad;
  wire [OBAW-1:0]     c_out_base;
  wire                c_dr_start; wire [EXT_AW-1:0] c_dr_ext_base;
  wire [OBAW-1:0]     c_dr_src_base; wire [LEN_W-1:0] c_dr_len;

  conv_seq #(.N(N), .K(K), .PMAX(PMAX), .IAW(IAW), .COORD_W(COORD_W),
             .EXT_AW(EXT_AW), .LEN_W(LEN_W), .WB_AW(WB_AW), .OBAW(OBAW),
             .REC_BITS(REC_BITS)) u_cs (
    .clk(clk), .rst_n(rst_n),
    .start(c_start), .rec(desc_rec), .za(za), .busy(c_busy), .done(c_done),
    .dma_start(c_dma_start), .dma_busy(dma_busy), .dma_done(dma_done),
    .dma_ext_base(c_dma_ext_base), .dma_dst_base(c_dma_dst_base), .dma_len(c_dma_len),
    .fill_wb(c_fill_wb),
    .wl_prep(wl_prep), .wl_swap(wl_swap), .wl_ready(wl_ready), .wl_src_base(wl_src_base),
    .wf_start(c_wf_start), .wf_busy(wf_busy), .wf_mode(c_wf_mode),
    .wf_kh(c_wf_kh), .wf_kw(c_wf_kw), .wf_stride(c_wf_stride), .wf_dil(c_wf_dil),
    .wf_pt(c_wf_pt), .wf_pl(c_wf_pl), .wf_Hin(c_wf_Hin), .wf_Win(c_wf_Win),
    .wf_Hout(c_wf_Hout), .wf_Wout(c_wf_Wout), .wf_icpb(c_wf_icpb), .wf_pad_value(c_wf_pad),
    .pass_start(pass_start), .first_pass(first_pass), .en(en),
    .drain_go(drain_go), .n_pos(n_pos), .out_base(c_out_base), .cur_oct(cur_oct),
    .dr_start(c_dr_start), .dr_busy(dr_busy), .dr_done(dr_done),
    .dr_ext_base(c_dr_ext_base), .dr_src_base(c_dr_src_base), .dr_len(c_dr_len));

  // ------------------------------------------------------------------------
  // sec_seq — the secondary-op sub-sequencer (4.2).
  // ------------------------------------------------------------------------
  wire                s_dma_start;  wire [EXT_AW-1:0] s_dma_ext_base;
  wire [IAW-1:0]      s_dma_dst_base; wire [LEN_W-1:0] s_dma_len; wire s_fill_wb;
  wire                s_wf_start, s_wf_mode;
  wire [3:0]          s_wf_kh, s_wf_kw, s_wf_stride, s_wf_dil;
  wire signed [COORD_W-1:0] s_wf_pt, s_wf_pl;
  wire [COORD_W-1:0]  s_wf_Hin, s_wf_Win, s_wf_Hout, s_wf_Wout;
  wire [IAW-1:0]      s_wf_icpb; wire signed [ACT_W-1:0] s_wf_pad;
  wire [OBAW-1:0]     s_out_base;
  wire                s_dr_start; wire [EXT_AW-1:0] s_dr_ext_base;
  wire [OBAW-1:0]     s_dr_src_base; wire [LEN_W-1:0] s_dr_len;

  sec_seq #(.N(N), .PMAX(PMAX), .IAW(IAW), .COORD_W(COORD_W),
            .EXT_AW(EXT_AW), .LEN_W(LEN_W), .OBAW(OBAW), .REC_BITS(REC_BITS)) u_ss (
    .clk(clk), .rst_n(rst_n),
    .start(s_start), .rec(desc_rec), .busy(s_busy), .done(s_done),
    .dma_start(s_dma_start), .dma_busy(dma_busy), .dma_done(dma_done),
    .dma_ext_base(s_dma_ext_base), .dma_dst_base(s_dma_dst_base), .dma_len(s_dma_len),
    .fill_wb(s_fill_wb),
    .wf_start(s_wf_start), .wf_busy(wf_busy), .wf_mode(s_wf_mode),
    .wf_kh(s_wf_kh), .wf_kw(s_wf_kw), .wf_stride(s_wf_stride), .wf_dil(s_wf_dil),
    .wf_pt(s_wf_pt), .wf_pl(s_wf_pl), .wf_Hin(s_wf_Hin), .wf_Win(s_wf_Win),
    .wf_Hout(s_wf_Hout), .wf_Wout(s_wf_Wout), .wf_icpb(s_wf_icpb), .wf_pad_value(s_wf_pad),
    .se_op(se_op), .se_load(se_load), .se_first(se_first), .se_drain_go(se_drain_go),
    .se_n_pos(se_n_pos), .out_base(s_out_base), .sec_in(sec_in),
    .dr_start(s_dr_start), .dr_busy(dr_busy), .dr_done(dr_done),
    .dr_ext_base(s_dr_ext_base), .dr_src_base(s_dr_src_base), .dr_len(s_dr_len));

  // ------------------------------------------------------------------------
  // Shared-datapath 2:1 MUX (only one sub-sequencer is active at a time).
  // ------------------------------------------------------------------------
  assign dma_start    = cur_is_sec ? s_dma_start    : c_dma_start;
  assign dma_ext_base = cur_is_sec ? s_dma_ext_base : c_dma_ext_base;
  assign dma_dst_base = cur_is_sec ? s_dma_dst_base : c_dma_dst_base;
  assign dma_len      = cur_is_sec ? s_dma_len      : c_dma_len;
  assign fill_wb      = cur_is_sec ? s_fill_wb      : c_fill_wb;

  assign wf_start     = cur_is_sec ? s_wf_start     : c_wf_start;
  assign wf_mode      = cur_is_sec ? s_wf_mode      : c_wf_mode;
  assign wf_kh        = cur_is_sec ? s_wf_kh        : c_wf_kh;
  assign wf_kw        = cur_is_sec ? s_wf_kw        : c_wf_kw;
  assign wf_stride    = cur_is_sec ? s_wf_stride    : c_wf_stride;
  assign wf_dil       = cur_is_sec ? s_wf_dil       : c_wf_dil;
  assign wf_pt        = cur_is_sec ? s_wf_pt        : c_wf_pt;
  assign wf_pl        = cur_is_sec ? s_wf_pl        : c_wf_pl;
  assign wf_Hin       = cur_is_sec ? s_wf_Hin       : c_wf_Hin;
  assign wf_Win       = cur_is_sec ? s_wf_Win       : c_wf_Win;
  assign wf_Hout      = cur_is_sec ? s_wf_Hout      : c_wf_Hout;
  assign wf_Wout      = cur_is_sec ? s_wf_Wout      : c_wf_Wout;
  assign wf_icpb      = cur_is_sec ? s_wf_icpb      : c_wf_icpb;
  assign wf_pad_value = cur_is_sec ? s_wf_pad       : c_wf_pad;

  assign out_base     = cur_is_sec ? s_out_base     : c_out_base;

  assign dr_start     = cur_is_sec ? s_dr_start     : c_dr_start;
  assign dr_ext_base  = cur_is_sec ? s_dr_ext_base  : c_dr_ext_base;
  assign dr_src_base  = cur_is_sec ? s_dr_src_base  : c_dr_src_base;
  assign dr_len       = cur_is_sec ? s_dr_len       : c_dr_len;
endmodule
