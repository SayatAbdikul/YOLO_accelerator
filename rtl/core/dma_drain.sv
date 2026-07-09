//============================================================================
// dma_drain.sv — on-chip-buffer -> generic-memory-port drain engine (doc 02 §6).
//
// The symmetric partner of dma_fill: the OUTPUT leg of the on-chip DMA. Given a
// drain descriptor (OBUF source base, external destination base, word count) it
// reads `len` words out of an on-chip buffer's READ port and streams them over
// the core's vehicle-independent generic memory-port WRITE channel (a valid/ready
// request + a valid/ready data stream) to external memory — bridged off-chip by
// the GPIO data-pump (tape-out) or an AXI/Wishbone master (standalone).
//
// Unlike the fill leg, the drain is NOT a trivial mirror, for two reasons that
// fight each other:
//   • the source is a REGISTERED-read SRAM (sram_sp): the word for an address
//     issued on cycle T returns RD_LAT cycles later, so reads must be pipelined;
//   • the sink STALLS (wr_data_ready drops — the GPIO link is slower than the
//     core clock), so in-flight reads can arrive with nowhere to go.
// A naive "issue one address, wait RD_LAT, hand it over, wait for accept" loses
// most of the throughput. Instead this engine PREFETCHES into a small skid FIFO
// and gates issue with a CREDIT check: it starts a new read only when the word
// that read will produce (RD_LAT cycles later) is guaranteed a free FIFO slot —
// (fifo occupancy + reads-in-flight) < depth. That invariant means the FIFO can
// never overflow and no word is ever dropped or duplicated, while still issuing
// one read per cycle (1 word/cycle out) whenever the sink keeps up. Single
// outstanding burst, in order; the Phase-4 sequencer issues drains back-to-back.
//
// FIFO depth must be >= RD_LAT + 2 for full throughput (steady occupancy is
// RD_LAT+1); FIFO_AW=2 (depth 4) covers the committed RD_LAT=1 IBUF/OBUF.
//============================================================================
module dma_drain #(
  parameter int DW      = 128,           // word width (= buffer word width)
  parameter int EXT_AW  = 24,            // external (data-pump) address width
  parameter int SRC_AW  = 12,            // on-chip buffer address width
  parameter int LEN_W   = 16,            // burst-length / word-count width
  parameter int RD_LAT  = 1,             // source SRAM read latency (>= 1)
  parameter int FIFO_AW = 2              // skid FIFO depth = 1<<FIFO_AW (>= RD_LAT+2)
)(
  input  logic                clk,
  input  logic                rst_n,
  // ---- drain descriptor ----
  input  logic                start,      // pulse: begin a drain
  input  logic [EXT_AW-1:0]   ext_base,   // external word address of word 0
  input  logic [SRC_AW-1:0]   src_base,   // buffer word address of word 0
  input  logic [LEN_W-1:0]    len,        // words to drain (>= 1)
  output logic                busy,
  output logic                done,       // 1-cycle pulse the cycle after last accept
  // ---- on-chip buffer READ port (registered; data RD_LAT cycles after addr) ----
  output logic                src_re,
  output logic [SRC_AW-1:0]   src_raddr,
  input  logic [DW-1:0]       src_rdata,
  // ---- generic memory-port WRITE channel (to the data-pump backend) ----
  output logic                wr_req_valid,
  input  logic                wr_req_ready,
  output logic [EXT_AW-1:0]   wr_req_addr,
  output logic [LEN_W-1:0]    wr_req_len,
  output logic                wr_data_valid,
  input  logic                wr_data_ready,
  output logic [DW-1:0]       wr_data
);
  localparam logic [1:0]  S_IDLE = 2'd0, S_REQ = 2'd1, S_DATA = 2'd2;
  localparam int          FD     = (1 << FIFO_AW);     // FIFO depth
  localparam [FIFO_AW:0]  FD_LVL = (1 << FIFO_AW);     // sized for the credit compare

  logic [1:0]        state;
  logic [EXT_AW-1:0] ext_q;
  logic [SRC_AW-1:0] src_q;
  logic [LEN_W-1:0]  len_q;
  logic [LEN_W-1:0]  rcnt;                 // reads issued (0..len)
  logic [LEN_W-1:0]  wcnt;                 // words accepted by the sink (0..len)
  logic              done_q;

  // ---- read-issue valid pipeline: a 1 rides alongside each issued read and
  //      pops out RD_LAT cycles later, the cycle src_rdata holds that word ----
  logic [RD_LAT-1:0] rvld;
  integer            sp;
  wire               prod_v = rvld[RD_LAT-1];          // src_rdata valid this cycle

  // ---- reads-in-flight credit counter (== popcount(rvld), kept as a counter so
  //      the issue gate stays simple/width-clean for any RD_LAT) ----
  logic [FIFO_AW:0]  inflight;

  // ---- skid FIFO between the registered read and the stalling sink ----
  logic [DW-1:0]       fmem [0:FD-1];
  logic [FIFO_AW-1:0]  head, tail;
  logic [FIFO_AW:0]    fcount;             // 0..FD

  wire pop      = wr_data_valid & wr_data_ready;       // an accepted sink beat
  // issue a read only when its future word is guaranteed a FIFO slot
  wire do_issue = (state == S_DATA) & (rcnt < len_q) &
                  ((fcount + inflight) < FD_LVL);
  wire last_pop = pop & (wcnt == len_q - 1'b1);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; ext_q <= '0; src_q <= '0; len_q <= '0;
      rcnt <= '0; wcnt <= '0; done_q <= 1'b0;
      rvld <= '0; inflight <= '0; head <= '0; tail <= '0; fcount <= '0;
    end else begin
      done_q <= last_pop;                  // registered 1-cycle done pulse

      // read-issue valid pipeline (for RD_LAT==1 the loop is empty -> 1 deep)
      rvld[0] <= do_issue;
      for (sp = 1; sp < RD_LAT; sp = sp + 1) rvld[sp] <= rvld[sp-1];

      // in-flight (issued, not yet landed) tracks popcount(rvld)
      if (do_issue & ~prod_v)      inflight <= inflight + 1'b1;
      else if (prod_v & ~do_issue) inflight <= inflight - 1'b1;

      // skid FIFO: push a landed read, pop an accepted sink beat
      if (prod_v) begin fmem[tail] <= src_rdata; tail <= tail + 1'b1; end
      if (pop)    head <= head + 1'b1;
      if (prod_v & ~pop)      fcount <= fcount + 1'b1;
      else if (pop & ~prod_v) fcount <= fcount - 1'b1;

      if (do_issue) rcnt <= rcnt + 1'b1;
      if (pop)      wcnt <= wcnt + 1'b1;

      case (state)
        S_IDLE: if (start) begin
                  ext_q <= ext_base; src_q <= src_base; len_q <= len;
                  rcnt <= '0; wcnt <= '0; state <= S_REQ;
                end
        S_REQ:  if (wr_req_ready) state <= S_DATA;
        S_DATA: if (last_pop)     state <= S_IDLE;   // last word accepted -> done
        default: state <= S_IDLE;
      endcase
    end
  end

  // read address = src_base + reads-issued (width-clean, both SRC_AW)
  wire [SRC_AW-1:0] raddr_w = src_q + rcnt[SRC_AW-1:0];

  assign src_re    = do_issue;
  assign src_raddr = raddr_w;

  assign wr_req_valid  = (state == S_REQ);
  assign wr_req_addr   = ext_q;
  assign wr_req_len    = len_q;

  assign wr_data_valid = (state == S_DATA) & (fcount != 0);
  assign wr_data       = fmem[head];

  assign busy = (state != S_IDLE);
  assign done = done_q;
endmodule
