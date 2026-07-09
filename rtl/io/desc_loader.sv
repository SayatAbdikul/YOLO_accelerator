//============================================================================
// desc_loader.sv — Phase-4 step 4.4b (part ii): descriptor-stream loader.
//
// On `ld_start` it issues ONE io_link READ burst of `count*NW` words from the
// off-chip descriptor region at word-address `base`, and streams each arriving
// DW-bit word straight into `desc_ram` at incrementing word addresses 0,1,2,...
// When the last word lands it pulses `ld_done`. `ld_busy` is high throughout.
//
// It speaks the SAME generic memory-port READ channel that dma_fill speaks
// (rd_req_valid/ready/addr/len + rd_data_valid/ready/data, single outstanding
// burst), so it drops onto io_link's read side unchanged — the descriptor load
// is just another transaction across the GPIO data-pump. The link's far end
// (io_link_dev / the real PSRAM pump) can stall freely: the FSM only advances on
// accepted beats, and rd_data_ready is held high while receiving, so no word is
// ever dropped or duplicated.
//============================================================================
module desc_loader #(
  parameter int DW     = 128,
  parameter int EXT_AW = 16,
  parameter int LEN_W  = 16,
  parameter int IDXW   = 8,                  // descriptor count width
  parameter int REC_BITS = 384,
  parameter int NDESC  = 16,                 // record capacity (matches desc_ram)
  parameter int NW     = REC_BITS / DW,      // words per record (3)
  parameter int WAW    = $clog2(NDESC*NW)    // word-address width (== desc_ram)
)(
  input  logic                clk,
  input  logic                rst_n,
  // ---- command ----
  input  logic                ld_start,      // 1-cycle pulse: begin a load
  input  logic [EXT_AW-1:0]   base,          // external word address of stream
  input  logic [IDXW-1:0]     count,         // number of records to load
  output logic                ld_busy,
  output logic                ld_done,       // 1-cycle pulse when complete
  // ---- generic memory-port READ channel (to io_link) ----
  output logic                rd_req_valid,
  input  logic                rd_req_ready,
  output logic [EXT_AW-1:0]   rd_req_addr,
  output logic [LEN_W-1:0]    rd_req_len,
  input  logic                rd_data_valid,
  output logic                rd_data_ready,
  input  logic [DW-1:0]       rd_data,
  // ---- desc_ram word write port ----
  output logic                we,
  output logic [WAW-1:0]      waddr,
  output logic [DW-1:0]       wdata
);
  localparam logic [1:0] S_IDLE = 2'd0, S_REQ = 2'd1, S_RX = 2'd2, S_DONE = 2'd3;
  logic [1:0]        state;
  logic [EXT_AW-1:0] base_q;
  logic [LEN_W-1:0]  nwords;                 // total words = count*NW
  logic [WAW-1:0]    widx;                   // next desc_ram word address
  logic [LEN_W-1:0]  rem;                    // words still to receive

  // count*NW kept in the LEN_W domain (no truncation warning under -Wall).
  wire [LEN_W-1:0] count_ext = {{(LEN_W-IDXW){1'b0}}, count};
  wire [LEN_W-1:0] words_req = count_ext * NW[LEN_W-1:0];

  wire rx_acc = rd_data_valid & rd_data_ready;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; base_q <= '0; nwords <= '0; widx <= '0; rem <= '0;
    end else begin
      case (state)
        S_IDLE: if (ld_start) begin
                  base_q <= base;
                  nwords <= words_req;
                  rem    <= words_req;
                  widx   <= '0;
                  // a zero-length load completes immediately
                  state  <= (words_req == '0) ? S_DONE : S_REQ;
                end
        S_REQ:  if (rd_req_ready) state <= S_RX;
        S_RX:   if (rx_acc) begin
                  widx <= widx + 1'b1;
                  if (rem == {{(LEN_W-1){1'b0}}, 1'b1}) state <= S_DONE; // last word
                  else rem <= rem - 1'b1;
                end
        S_DONE: state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end

  // ---- read-request channel ----
  assign rd_req_valid  = (state == S_REQ);
  assign rd_req_addr   = base_q;
  assign rd_req_len    = nwords;
  assign rd_data_ready = (state == S_RX);

  // ---- desc_ram write ----
  assign we    = rx_acc;
  assign waddr = widx;
  assign wdata = rd_data;

  // ---- status ----
  assign ld_busy = (state != S_IDLE);
  assign ld_done = (state == S_DONE);
endmodule
