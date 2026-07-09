//============================================================================
// param_loader.sv — Phase-4 step 4.6: per-layer PARAM-BLOCK loader.
//
// A one-shot sibling of desc_loader. On `pp_start` it issues ONE io_link READ
// burst of `nwords` DW-bit words from the off-chip param region at word-address
// `base` (the descriptor's req_addr) and streams each arriving word into
// param_ram at incrementing word addresses 0,1,2,... When the last word lands it
// pulses `pp_done`; `pp_busy` is high throughout. The sequencer issues this
// BETWEEN the descriptor fetch and the datapath run for each layer that needs
// quant/sec params (CONV / CONCAT / ELTADD), so it is strictly time-disjoint
// from desc_loader, lut_loader and dma_fill on the shared READ channel.
//
// Speaks the SAME generic memory-port READ channel as desc_loader / dma_fill, so
// it drops onto the io_link read side through the same arbiter unchanged.
//============================================================================
module param_loader #(
  parameter int DW     = 128,
  parameter int EXT_AW = 16,
  parameter int LEN_W  = 16,
  parameter int PD32   = 1024,                 // param_ram i32 capacity
  parameter int WPB    = DW / 32,              // i32 per DW word (4)
  parameter int WAW    = $clog2(PD32 / WPB)    // DW-word address width (== param_ram)
)(
  input  logic                clk,
  input  logic                rst_n,
  // ---- command ----
  input  logic                pp_start,        // 1-cycle pulse: begin a load
  input  logic [EXT_AW-1:0]   base,            // external word address of the block
  input  logic [LEN_W-1:0]    nwords,          // DW words to fetch
  output logic                pp_busy,
  output logic                pp_done,          // 1-cycle pulse when complete
  // ---- generic memory-port READ channel (to io_link arbiter) ----
  output logic                rd_req_valid,
  input  logic                rd_req_ready,
  output logic [EXT_AW-1:0]   rd_req_addr,
  output logic [LEN_W-1:0]    rd_req_len,
  input  logic                rd_data_valid,
  output logic                rd_data_ready,
  input  logic [DW-1:0]       rd_data,
  // ---- param_ram word write port ----
  output logic                we,
  output logic [WAW-1:0]      waddr,
  output logic [DW-1:0]       wdata
);
  localparam logic [1:0] S_IDLE = 2'd0, S_REQ = 2'd1, S_RX = 2'd2, S_DONE = 2'd3;
  logic [1:0]        state;
  logic [EXT_AW-1:0] base_q;
  logic [LEN_W-1:0]  nwords_q;
  logic [WAW-1:0]    widx;
  logic [LEN_W-1:0]  rem;

  wire rx_acc = rd_data_valid & rd_data_ready;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; base_q <= '0; nwords_q <= '0; widx <= '0; rem <= '0;
    end else begin
      case (state)
        S_IDLE: if (pp_start) begin
                  base_q   <= base;
                  nwords_q <= nwords;
                  rem      <= nwords;
                  widx     <= '0;
                  state    <= (nwords == '0) ? S_DONE : S_REQ;   // zero-length completes
                end
        S_REQ:  if (rd_req_ready) state <= S_RX;
        S_RX:   if (rx_acc) begin
                  widx <= widx + 1'b1;
                  if (rem == {{(LEN_W-1){1'b0}}, 1'b1}) state <= S_DONE;  // last word
                  else rem <= rem - 1'b1;
                end
        S_DONE: state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end

  assign rd_req_valid  = (state == S_REQ);
  assign rd_req_addr   = base_q;
  assign rd_req_len    = nwords_q;
  assign rd_data_ready = (state == S_RX);

  assign we    = rx_acc;
  assign waddr = widx;
  assign wdata = rd_data;

  assign pp_busy = (state != S_IDLE);
  assign pp_done = (state == S_DONE);
endmodule
