//============================================================================
// dma_fill.sv — generic-memory-port -> on-chip-buffer fill engine (doc 02 §6).
//
// One leg of the on-chip DMA. Given a fill descriptor (external base address,
// destination buffer base, word count) it issues a single burst READ on the
// core's vehicle-independent generic memory port (a valid/ready request + a
// valid/ready data stream) and writes each returned word into a buffer's write
// port (IBUF / WBUF sram_sp: we/waddr/wdata). The memory port is bridged
// off-chip by the GPIO data-pump backend (tape-out) or an AXI/Wishbone master
// (standalone) — this engine is backend-agnostic.
//
// Backpressure both directions: it holds rd_req_valid until the backend accepts
// the burst, and tolerates an intermittent rd_data_valid (the GPIO link is
// slower than the core clock, so the source WILL stall) — it advances and
// writes only on an accepted data beat, one word/cycle into the buffer. Single
// outstanding burst, no reordering; the descriptor sequencer (Phase 4) issues
// fills back-to-back. Drain-out (buffer -> memory port) is the symmetric write
// engine, added with the result path.
//============================================================================
module dma_fill #(
  parameter int DW     = 128,            // word width (= buffer word width)
  parameter int EXT_AW = 24,             // external (data-pump) address width
  parameter int DST_AW = 12,             // on-chip buffer address width
  parameter int LEN_W  = 16              // burst-length / word-count width
)(
  input  logic                clk,
  input  logic                rst_n,
  // ---- fill descriptor ----
  input  logic                start,      // pulse: begin a fill
  input  logic [EXT_AW-1:0]   ext_base,   // external word address of word 0
  input  logic [DST_AW-1:0]   dst_base,   // buffer word address of word 0
  input  logic [LEN_W-1:0]    len,        // words to fill (>= 1)
  output logic                busy,
  output logic                done,       // 1-cycle pulse the cycle after last word lands
  // ---- generic memory-port READ channel (to the data-pump backend) ----
  output logic                rd_req_valid,
  input  logic                rd_req_ready,
  output logic [EXT_AW-1:0]   rd_req_addr,
  output logic [LEN_W-1:0]    rd_req_len,
  input  logic                rd_data_valid,
  output logic                rd_data_ready,
  input  logic [DW-1:0]       rd_data,
  // ---- destination buffer write port (IBUF / WBUF) ----
  output logic                dst_we,
  output logic [DST_AW-1:0]   dst_waddr,
  output logic [DW-1:0]       dst_wdata
);
  localparam logic [1:0] S_IDLE = 2'd0, S_REQ = 2'd1, S_DATA = 2'd2;

  logic [1:0]        state;
  logic [EXT_AW-1:0] ext_q;
  logic [DST_AW-1:0] dst_q;
  logic [LEN_W-1:0]  len_q;
  logic [LEN_W-1:0]  cnt;                  // words accepted so far
  logic              done_q;

  wire beat      = rd_data_valid & rd_data_ready;       // an accepted data word
  wire last_beat = beat & (cnt == len_q - 1'b1);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; ext_q <= '0; dst_q <= '0; len_q <= '0; cnt <= '0; done_q <= 1'b0;
    end else begin
      done_q <= last_beat;                 // registered 1-cycle done pulse
      case (state)
        S_IDLE: if (start) begin
                  ext_q <= ext_base; dst_q <= dst_base; len_q <= len;
                  cnt <= '0; state <= S_REQ;
                end
        S_REQ:  if (rd_req_ready) state <= S_DATA;
        S_DATA: if (beat) begin
                  cnt <= cnt + 1'b1;
                  if (last_beat) state <= S_IDLE;
                end
        default: state <= S_IDLE;
      endcase
    end
  end

  // destination write address = dst_base + words-written (wraps within buffer;
  // caller guarantees dst_base+len <= depth). Width-clean: both operands DST_AW.
  wire [DST_AW-1:0] waddr_w = dst_q + cnt[DST_AW-1:0];

  assign rd_req_valid  = (state == S_REQ);
  assign rd_req_addr   = ext_q;
  assign rd_req_len    = len_q;
  assign rd_data_ready = (state == S_DATA);

  assign dst_we    = (state == S_DATA) & beat;
  assign dst_waddr = waddr_w;
  assign dst_wdata = rd_data;

  assign busy = (state != S_IDLE);
  assign done = done_q;
endmodule
