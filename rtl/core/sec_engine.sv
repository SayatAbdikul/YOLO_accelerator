//============================================================================
// sec_engine.sv — Phase-3 step-4c secondary-op datapath (doc 02 §4).
//
// The result-path analogue of conv_engine for the ops that do NOT use the MAC
// array: maxpool, nearest-2x upsample, channel concat (rescale), elementwise
// add. It consumes the SAME winform column stream conv_engine does (one N-lane
// INT8 column per output position, col_valid/col_pos/col_vec) and produces the
// SAME drain interface (drain_valid/drain_pos/y_codes) into out_stage -> OBUF,
// so it drops straight into the integrated IBUF/OBUF/DMA dataflow with no other
// changes. The new hardware is just sbuf (the INT8 "small drain-path buffer")
// plus the per-lane compute primitives already proven standalone in tb_secondary
// (maxpool_win / concat_rescale / eltwise_add) — wired N-wide.
//
// Four ops (op[1:0]), two drain styles:
//   POOL (0): winform runs WF_CONV with pad_value=INT8_MIN over the KH·KW pool
//     taps; each tap-pass streams P columns and sbuf accumulates a per-lane
//     RUNNING MAX (first_pass loads, later passes max() via maxpool_win W=2) —
//     the max-reduction analogue of abuf's running INT32 sum. After the last
//     pass, drain_go walks sbuf 0..n_pos-1 to OBUF. NO requant: maxpool
//     preserves scale (z_out = z_in), so the drained word is the buffered max.
//   UP2 (1): winform runs WF_UP2 (1 pass); each formed column already IS the
//     output (nearest-neighbour replicate), drained AS it streams. No buffer.
//   CONCAT (2): one identity winform sweep per input; each column is rescaled to
//     the common output scale (concat_rescale, per-tensor M=s_in/s_out) and
//     drained AS it streams. CONCAT placement is the out_stage out_base the
//     caller assigns each input (adjacent channel-group slots) — no data copy.
//   ELT (3): two identity sweeps. Sweep 1 (load_en=1) stores operand A into
//     sbuf; sweep 2 (load_en=0) reads A at the streaming column's position and
//     adds operand B (eltwise_add, TFLite scale-aligned) — drained AS B streams.
//
// drain_valid is the walk (POOL) or the producing column stream (UP2/CONCAT/ELT
// when ~load_en). The Phase-4 sequencer will drive op/load_en/params from a
// descriptor; the TB stands in for it now. Bit-exact vs argus.ops.{maxpool_int8,
// upsample_nn2x, concat_rescale, eltwise_add_int8} — see dv/unit/tb_sec_path.sv.
//============================================================================
module sec_engine
  import argus_pkg::*;
#(
  parameter int N    = ARRAY_N,          // lanes (array columns, 16)
  parameter int PMAX = 128,              // max output-tile positions (sbuf depth)
  parameter int AW   = $clog2(PMAX),     // position-address width
  parameter int CW   = $clog2(PMAX+1),   // position-count width (0..PMAX)
  parameter int POSW = 8                 // winform col_pos width (MAXPOS=256 -> 8)
)(
  input  logic                  clk,
  input  logic                  rst_n,
  // ---- op select ----
  input  logic [1:0]            op,           // 0=POOL 1=UP2 2=CONCAT 3=ELT
  // ---- load / accumulate control ----
  input  logic                  load_en,      // col stream writes sbuf (POOL acc / ELT load A)
  input  logic                  first_pass,   // POOL pass 0 => load, else running max
  // ---- column stream in (from winform) ----
  input  logic                  col_valid,
  input  logic [POSW-1:0]       col_pos,
  input  logic [N*ACT_W-1:0]    col_vec,
  // ---- concat params (per-tensor, shared across lanes) ----
  input  logic signed [31:0]    cc_zin,
  input  logic signed [31:0]    cc_zout,
  input  logic signed [31:0]    cc_mant,
  input  logic signed [31:0]    cc_sh,
  // ---- eltwise params (per-tensor) ----
  input  logic signed [31:0]    ea_za,
  input  logic signed [31:0]    ea_zb,
  input  logic signed [31:0]    ea_zo,
  input  logic signed [31:0]    ea_am,
  input  logic signed [31:0]    ea_bm,
  input  logic signed [31:0]    ea_om,
  input  logic signed [31:0]    ea_ash,
  input  logic signed [31:0]    ea_bsh,
  input  logic signed [31:0]    ea_osh,
  // ---- pool/up2 drain walk ----
  input  logic                  drain_go,     // pulse: start draining n_pos positions (POOL)
  input  logic [CW-1:0]         n_pos,
  // ---- drain out (to out_stage) ----
  output logic                  drain_valid,
  output logic [AW-1:0]         drain_pos,
  output logic [N*ACT_W-1:0]    y_codes
);
  localparam int  LA       = ACT_W;
  // NB: SEC_* (not OP_*) — argus_pkg's descriptor-opcode enum already defines
  // OP_CONCAT etc., and a clashing localparam trips verilator VARHIDDEN. These
  // are sec_engine's private 2-bit mode select, distinct from the 4-bit opcodes.
  localparam logic [1:0] SEC_POOL = 2'd0, SEC_UP2 = 2'd1, SEC_CONCAT = 2'd2, SEC_ELT = 2'd3;

  // ---- drain-walk sequencer (POOL): identical to conv_engine's ------------
  logic          draining;
  logic [CW-1:0] dc;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      draining <= 1'b0;
      dc       <= '0;
    end else if (drain_go) begin
      draining <= 1'b1;
      dc       <= '0;
    end else if (draining) begin
      if (dc == n_pos - 1'b1) draining <= 1'b0;
      dc <= dc + 1'b1;
    end
  end

  // ---- sbuf: running-max accumulator (POOL) / operand-A hold (ELT) --------
  // write address = the streaming column position; read address = the drain
  // walk position while draining, else the streaming column position (serves
  // both the POOL read-modify-write and the ELT operand-A read).
  wire [AW-1:0]      sb_waddr = col_pos[AW-1:0];
  wire [AW-1:0]      sb_raddr = draining ? dc[AW-1:0] : col_pos[AW-1:0];
  wire               sb_we    = load_en & col_valid;
  wire [N*ACT_W-1:0] sb_rdata;
  wire [N*ACT_W-1:0] sb_wdata;

  sbuf #(.NLANES(N), .PMAX(PMAX)) u_sb (
    .clk(clk), .we(sb_we), .waddr(sb_waddr), .wdata_vec(sb_wdata),
    .raddr(sb_raddr), .rdata_vec(sb_rdata)
  );

  // ---- per-lane compute: reuse the verified secondary-op primitives -------
  wire [N*ACT_W-1:0] y_stream;
  genvar l;
  generate
    for (l = 0; l < N; l = l + 1) begin : lane
      wire signed [LA-1:0] cv = $signed(col_vec [l*LA +: LA]);   // streamed column code (B for ELT)
      wire signed [LA-1:0] sv = $signed(sb_rdata[l*LA +: LA]);   // stored code (max so far / A for ELT)

      // running max: max(streamed, stored). first tap loads the streamed code.
      wire signed [LA-1:0] mx;
      maxpool_win #(.W(2)) u_mx (.win({cv, sv}), .y(mx));
      assign sb_wdata[l*LA +: LA] = (op == SEC_POOL) ? (first_pass ? cv : mx) : cv;

      // concat: per-lane rescale to the common output scale (per-tensor params)
      wire signed [LA-1:0] ccy;
      concat_rescale u_cc (
        .x_code(cv), .z_in(cc_zin), .z_out(cc_zout), .mant(cc_mant), .shift(cc_sh), .y(ccy)
      );

      // eltwise add: A (stored, sbuf) + B (streamed column)
      wire signed [LA-1:0] eay;
      eltwise_add u_ea (
        .a_code(sv), .b_code(cv),
        .za(ea_za), .zb(ea_zb), .zo(ea_zo),
        .a_mant(ea_am), .b_mant(ea_bm), .o_mant(ea_om),
        .a_sh(ea_ash), .b_sh(ea_bsh), .o_sh(ea_osh), .y(eay)
      );

      // stream-drive output (UP2 identity / CONCAT rescale / ELT add)
      assign y_stream[l*LA +: LA] = (op == SEC_UP2)    ? cv  :
                                    (op == SEC_CONCAT) ? ccy : eay;

      // engine output: POOL drains the buffered max (sv @ dc); others stream
      assign y_codes[l*LA +: LA] = (op == SEC_POOL) ? sv : y_stream[l*LA +: LA];
    end
  endgenerate

  // ---- drain handshake: walk for POOL, producing column stream otherwise --
  assign drain_valid = (op == SEC_POOL) ? draining         : (col_valid & ~load_en);
  assign drain_pos   = (op == SEC_POOL) ? dc[AW-1:0]       : col_pos[AW-1:0];
endmodule
