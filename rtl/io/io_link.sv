//============================================================================
// io_link.sv — GPIO data-pump backend (Phase-4 step 4.4): the on-chip master
// that bridges the core's generic memory port to the off-chip source-
// synchronous parallel GPIO link (doc 02 §6, the "Caravel backend").
//
// CORE side: it presents EXACTLY the generic memory port that dma_fill /
// dma_drain already speak — rd_req/rd_data + wr_req/wr_data, DW-bit words,
// valid/ready, a single outstanding burst — so it drops straight in where the
// behavioural mem_pump_model sat in the Phase-3 DMA TBs. Nothing upstream of the
// memory port changes; the data-pump simply stops being magic memory and
// becomes a pin bundle.
//
// LINK side: it serializes each transaction onto a narrow FLIT_W-bit bundle
// with a plain valid/ready (strobe-qualified) handshake in EACH direction:
//
//   downstream (chip -> dev):  o_valid / o_data[FLIT_W-1:0] / i_ready
//   upstream   (dev -> chip):  i_valid / i_data[FLIT_W-1:0] / o_ready
//
// A transaction is framed downstream as 3 control flits — CMD, ADDR, LEN — then
//   READ : the device streams len*NF data flits UPSTREAM   (LSB flit first)
//   WRITE: the chip   streams len*NF data flits DOWNSTREAM (LSB flit first)
// where NF = DW/FLIT_W flits reassemble one DW-bit memory word. The link is
// half-duplex at the transaction level (read XOR write — the sequencer never
// fills and drains at once); a read is preferred when both requests stand.
//
// Backpressure is honoured both ways: the slow link stalls (i_ready/i_valid
// drop) AND the core-side data streams stall (rd_data_ready low / wr_data_valid
// low) — the FSM only advances on accepted beats, so no flit or word is ever
// dropped or duplicated. The literal forwarded-strobe + async-FIFO clock
// crossing (doc 02 §8) is a physical-design concern; here both ends share the
// core clock and `*_valid` stands in for the strobe-qualified beat — the
// framing / handshake / serialization this module owns are domain-independent.
//
// CONFIG NOTE: the committed bring-up point is a 16-bit link (FLIT_W=16). The
// external address and burst length are now SENT AS MULTIPLE FLITS, LSB flit
// first, so EXT_AW and LEN_W may exceed FLIT_W — needed to address a real-net
// device image whose far byte/word addresses run well past 16 bits. ADDR rides
//   NA = ceil(EXT_AW / FLIT_W)  flits   and   LEN rides NL = ceil(LEN_W/FLIT_W).
// When EXT_AW<=FLIT_W and LEN_W<=FLIT_W (NA==NL==1) this collapses to the
// original single-flit framing BIT-IDENTICALLY (the shift/count degenerate to a
// single pass), so the 16-bit backend is unchanged. DW must stay a multiple of
// FLIT_W. The far end (io_link_dev / the real PSRAM pump) mirrors the same
// LSB-first multi-flit ADDR/LEN reassembly.
//============================================================================
module io_link #(
  parameter int DW     = 128,            // memory-port word width (= buffer word)
  parameter int EXT_AW = 16,             // external word-address width (multi-flit)
  parameter int LEN_W  = 16,             // burst-length width          (multi-flit)
  parameter int FLIT_W = 16              // narrow GPIO link width
)(
  input  logic                clk,
  input  logic                rst_n,
  // ---- status ----
  output logic                busy,         // a transaction is crossing the link
  // ---- generic memory-port READ channel (from dma_fill) ----
  input  logic                rd_req_valid,
  output logic                rd_req_ready,
  input  logic [EXT_AW-1:0]   rd_req_addr,
  input  logic [LEN_W-1:0]    rd_req_len,
  output logic                rd_data_valid,
  input  logic                rd_data_ready,
  output logic [DW-1:0]       rd_data,
  // ---- generic memory-port WRITE channel (from dma_drain) ----
  input  logic                wr_req_valid,
  output logic                wr_req_ready,
  input  logic [EXT_AW-1:0]   wr_req_addr,
  input  logic [LEN_W-1:0]    wr_req_len,
  input  logic                wr_data_valid,
  output logic                wr_data_ready,
  input  logic [DW-1:0]       wr_data,
  // ---- narrow source-synchronous GPIO link (to the off-chip data-pump) ----
  output logic                o_valid,      // chip -> dev flit valid (strobe)
  output logic [FLIT_W-1:0]   o_data,
  input  logic                i_ready,      // dev accepts a downstream flit
  input  logic                i_valid,      // dev -> chip flit valid (strobe)
  input  logic [FLIT_W-1:0]   i_data,
  output logic                o_ready       // chip accepts an upstream flit
);
  localparam int          NF    = DW / FLIT_W;          // data flits per word
  localparam logic [7:0]  NF_M1 = NF[7:0] - 8'd1;       // last-data-flit index
  // multi-flit ADDR / LEN: ceil(width / FLIT_W) flits, LSB flit first
  localparam int          NA    = (EXT_AW + FLIT_W - 1) / FLIT_W; // ADDR flits
  localparam int          NL    = (LEN_W  + FLIT_W - 1) / FLIT_W; // LEN  flits
  localparam logic [7:0]  NA_M1 = NA[7:0] - 8'd1;       // last ADDR-flit index
  localparam logic [7:0]  NL_M1 = NL[7:0] - 8'd1;       // last LEN-flit index

  localparam logic [2:0]  L_IDLE  = 3'd0, L_CMD   = 3'd1, L_ADDR = 3'd2,
                          L_LEN   = 3'd3, L_RD    = 3'd4, L_RDOUT= 3'd5,
                          L_WPULL = 3'd6, L_WR    = 3'd7;

  logic [2:0]            state;
  logic                 is_wr;
  logic [NA*FLIT_W-1:0] addr_q;          // ADDR shift reg (LSB flit first out)
  logic [NL*FLIT_W-1:0] len_q;           // LEN  shift reg (LSB flit first out)
  logic [DW-1:0]        dsr;             // data shift register (LSB flit first)
  logic [7:0]           fc;              // flit counter (ADDR/LEN phase & word)
  logic [LEN_W-1:0]     wc;              // words remaining in the burst

  wire [FLIT_W-1:0]  cmd_flit = {{(FLIT_W-1){1'b0}}, is_wr};

  // accepted-beat handshakes
  wire dn_acc = o_valid & i_ready;       // a downstream flit left the chip
  wire up_acc = i_valid & o_ready;       // an upstream flit reached the chip

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= L_IDLE; is_wr <= 1'b0; addr_q <= '0; len_q <= '0;
      dsr <= '0; fc <= '0; wc <= '0;
    end else begin
      case (state)
        L_IDLE: begin
          fc <= '0;                             // ADDR/LEN flit phase starts at 0
          if (rd_req_valid) begin
            is_wr  <= 1'b0;
            addr_q <= {{(NA*FLIT_W-EXT_AW){1'b0}}, rd_req_addr};  // zero-extend
            len_q  <= {{(NL*FLIT_W-LEN_W ){1'b0}}, rd_req_len };
            wc     <= rd_req_len;
            state  <= L_CMD;
          end else if (wr_req_valid) begin
            is_wr  <= 1'b1;
            addr_q <= {{(NA*FLIT_W-EXT_AW){1'b0}}, wr_req_addr};
            len_q  <= {{(NL*FLIT_W-LEN_W ){1'b0}}, wr_req_len };
            wc     <= wr_req_len;
            state  <= L_CMD;
          end
        end
        L_CMD:  if (dn_acc) state <= L_ADDR;
        // ---- ADDR / LEN: clock NA / NL flits out, LSB flit first ----
        L_ADDR: if (dn_acc) begin
                  addr_q <= addr_q >> FLIT_W;
                  if (fc == NA_M1) begin fc <= '0; state <= L_LEN; end
                  else fc <= fc + 8'd1;
                end
        L_LEN:  if (dn_acc) begin
                  len_q <= len_q >> FLIT_W;
                  if (fc == NL_M1) begin
                    fc <= '0;
                    state <= is_wr ? L_WPULL : L_RD;
                  end else fc <= fc + 8'd1;
                end
        // ---- READ: shift NF flits up into a word, then hand it to dma_fill ----
        L_RD: if (up_acc) begin
                dsr <= {i_data, dsr[DW-1:FLIT_W]};   // LSB flit first
                if (fc == NF_M1) begin fc <= '0; state <= L_RDOUT; end
                else fc <= fc + 8'd1;
              end
        L_RDOUT: if (rd_data_ready) begin
                   if (wc == {{(LEN_W-1){1'b0}},1'b1}) state <= L_IDLE;  // last word
                   else begin wc <= wc - 1'b1; fc <= '0; state <= L_RD; end
                 end
        // ---- WRITE: pull a word from dma_drain, shift NF flits down ----
        L_WPULL: if (wr_data_valid) begin
                   dsr <= wr_data; fc <= '0; state <= L_WR;
                 end
        L_WR: if (dn_acc) begin
                dsr <= dsr >> FLIT_W;
                if (fc == NF_M1) begin
                  fc <= '0;
                  if (wc == {{(LEN_W-1){1'b0}},1'b1}) state <= L_IDLE;  // last word
                  else begin wc <= wc - 1'b1; state <= L_WPULL; end
                end else fc <= fc + 8'd1;
              end
        default: state <= L_IDLE;
      endcase
    end
  end

  // ---- memory-port outputs ----
  // accept a request only in IDLE; read wins if both stand.
  assign rd_req_ready  = (state == L_IDLE) & rd_req_valid;
  assign wr_req_ready  = (state == L_IDLE) & ~rd_req_valid & wr_req_valid;
  assign rd_data_valid = (state == L_RDOUT);
  assign rd_data       = dsr;
  assign wr_data_ready = (state == L_WPULL);

  // busy stays high until the LAST flit has crossed the link — a drain is not
  // durable in external memory just because dma_drain's `done` (sink handoff)
  // fired; the sequencer must wait on this before reusing the region.
  assign busy = (state != L_IDLE);

  // ---- link outputs ----
  assign o_valid = (state == L_CMD) | (state == L_ADDR) |
                   (state == L_LEN) | (state == L_WR);
  assign o_data  = (state == L_CMD)  ? cmd_flit          :
                   (state == L_ADDR) ? addr_q[FLIT_W-1:0] :  // current ADDR flit
                   (state == L_LEN)  ? len_q[FLIT_W-1:0]  :  // current LEN  flit
                                       dsr[FLIT_W-1:0];      // L_WR data flit
  assign o_ready = (state == L_RD);
endmodule
