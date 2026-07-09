//============================================================================
// lut_loader.sv — Phase-4 step 4.6: per-layer activation-LUT loader.
//
// On `ll_start` it fetches the 256-byte activation table for the current conv
// layer from the off-chip LUT region at word-address `base` (the descriptor's
// lut_addr) as NLW = 256/(DW/8) io_link READ words, buffers them, then streams
// the 256 entries one byte at a time onto the act_lut broadcast load port
// (lut_load / lut_addr / lut_data 0..255) that conv_engine's per-lane tables
// share. It replaces the tb_seq_subgraph / tb_argus_e2e harness loop that poked
// the LUT in before GO — now every conv layer DMAs its own table.
//
// Word k (LSB-first over the link) carries entries [k*BPW .. k*BPW+BPW-1]; the
// buffer is a flat little-endian byte vector, so entry i = lbuf[i*8 +: 8].
// Shares the io_link READ channel via the same time-disjoint arbiter as
// desc_loader / param_loader / dma_fill (the loader runs at layer entry only).
//============================================================================
module lut_loader #(
  parameter int DW     = 128,
  parameter int EXT_AW = 16,
  parameter int LEN_W  = 16,
  parameter int NENT   = 256,                 // LUT entries (INT8 -> INT8)
  parameter int BPW    = DW / 8,              // LUT bytes per link word (16)
  parameter int NLW    = NENT / BPW           // link words per table (16)
)(
  input  logic                clk,
  input  logic                rst_n,
  // ---- command ----
  input  logic                ll_start,        // 1-cycle pulse: begin a load
  input  logic [EXT_AW-1:0]   base,            // external word address of the table
  output logic                ll_busy,
  output logic                ll_done,          // 1-cycle pulse when complete
  // ---- generic memory-port READ channel (to io_link arbiter) ----
  output logic                rd_req_valid,
  input  logic                rd_req_ready,
  output logic [EXT_AW-1:0]   rd_req_addr,
  output logic [LEN_W-1:0]    rd_req_len,
  input  logic                rd_data_valid,
  output logic                rd_data_ready,
  input  logic [DW-1:0]       rd_data,
  // ---- act_lut broadcast load port ----
  output logic                lut_load,
  output logic [7:0]          lut_addr,
  output logic signed [7:0]   lut_data
);
  localparam int EAW = $clog2(NENT);                  // entry counter width (8)
  localparam logic [2:0] S_IDLE=3'd0, S_REQ=3'd1, S_RX=3'd2, S_EMIT=3'd3, S_DONE=3'd4;
  logic [2:0]          state;
  logic [EXT_AW-1:0]   base_q;
  logic [$clog2(NLW)-1:0] widx;                       // received-word index
  logic [LEN_W-1:0]    rem;                           // words still to receive
  logic [EAW-1:0]      eidx;                          // emit entry index 0..255
  logic [NENT*8-1:0]   lbuf;                          // flat little-endian byte buffer

  wire rx_acc = rd_data_valid & rd_data_ready;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; base_q <= '0; widx <= '0; rem <= '0; eidx <= '0; lbuf <= '0;
    end else begin
      case (state)
        S_IDLE: if (ll_start) begin
                  base_q <= base;
                  rem    <= NLW[LEN_W-1:0];
                  widx   <= '0;
                  eidx   <= '0;
                  state  <= S_REQ;
                end
        S_REQ:  if (rd_req_ready) state <= S_RX;
        S_RX:   if (rx_acc) begin
                  lbuf[widx*DW +: DW] <= rd_data;
                  widx <= widx + 1'b1;
                  if (rem == {{(LEN_W-1){1'b0}}, 1'b1}) state <= S_EMIT;  // last word
                  else rem <= rem - 1'b1;
                end
        S_EMIT: begin
                  if (eidx == EAW'(NENT-1)) state <= S_DONE;
                  eidx <= eidx + 1'b1;
                end
        S_DONE: state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end

  assign rd_req_valid  = (state == S_REQ);
  assign rd_req_addr   = base_q;
  assign rd_req_len    = NLW[LEN_W-1:0];
  assign rd_data_ready = (state == S_RX);

  assign lut_load = (state == S_EMIT);
  assign lut_addr = eidx;
  assign lut_data = $signed(lbuf[eidx*8 +: 8]);

  assign ll_busy = (state != S_IDLE);
  assign ll_done = (state == S_DONE);
endmodule
