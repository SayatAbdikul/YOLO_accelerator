//============================================================================
// io_link_dev.sv — behavioural DV model of the OFF-CHIP data-pump device that
// sits at the far end of the GPIO link (the FPGA/MCU + PSRAM, doc 02 §6). It is
// the link-side counterpart of mem_pump_model: same backing array `xmem`, same
// role (full off-chip round trip — fill from one region, drain into another),
// but reached through the narrow FLIT_W-bit source-synchronous link that
// `io_link` drives, instead of a wide behavioural memory port. NOT synthesized.
//
// Protocol mirror of io_link (LSB flit first; NF = DW/FLIT_W flits per word):
//   * receive the control flits downstream: CMD (bit0 = write), then ADDR over
//     NA = ceil(EXT_AW/FLIT_W) flits, then LEN over NL = ceil(LEN_W/FLIT_W)
//     flits — LSB flit first, reassembled into `base` / `wcnt`;
//   * READ  (CMD.bit0==0): stream len*NF data flits UPSTREAM from xmem;
//   * WRITE (CMD.bit0==1): absorb len*NF data flits DOWNSTREAM into xmem.
//
// Like mem_pump_model it injects periodic 1-in-4 stalls — the slow link WILL
// stall — to prove io_link tolerates a stalling far end in BOTH directions:
//   * read source : drops u_valid  when ph==3;
//   * write sink  : drops d_ready  when ph==1  (offset, so both legs get tested).
// `xmem` is loaded / checked hierarchically from the testbench.
//============================================================================
module io_link_dev #(
  parameter int DW     = 128,
  parameter int EXT_AW = 16,
  parameter int LEN_W  = 16,
  parameter int FLIT_W = 16,
  parameter int DEPTH  = 4096
)(
  input  logic                clk,
  input  logic                rst_n,
  // ---- narrow link (mirror of io_link: downstream in, upstream out) ----
  input  logic                d_valid,     // chip -> dev flit valid
  input  logic [FLIT_W-1:0]   d_data,
  output logic                d_ready,     // dev accepts a downstream flit
  output logic                u_valid,     // dev -> chip flit valid
  output logic [FLIT_W-1:0]   u_data,
  input  logic                u_ready      // chip accepts an upstream flit
);
  logic [DW-1:0] xmem [0:DEPTH-1];

  localparam int          NF    = DW / FLIT_W;
  localparam logic [7:0]  NF_M1 = NF[7:0] - 8'd1;
  // multi-flit ADDR / LEN reassembly (mirror of io_link)
  localparam int          NA    = (EXT_AW + FLIT_W - 1) / FLIT_W;
  localparam int          NL    = (LEN_W  + FLIT_W - 1) / FLIT_W;
  localparam logic [7:0]  NA_M1 = NA[7:0] - 8'd1;
  localparam logic [7:0]  NL_M1 = NL[7:0] - 8'd1;

  localparam logic [2:0]  D_IDLE = 3'd0, D_ADDR = 3'd1, D_LEN  = 3'd2,
                          D_RDLD = 3'd3, D_RD   = 3'd4, D_WR   = 3'd5;

  logic [2:0]            state;
  logic                 is_wr;
  logic [NA*FLIT_W-1:0] addr_sr;          // ADDR reassembly (LSB flit first in)
  logic [NL*FLIT_W-1:0] len_sr;           // LEN  reassembly
  wire  [EXT_AW-1:0]    base = addr_sr[EXT_AW-1:0];
  logic [LEN_W-1:0]  wcnt;               // total words in the burst
  logic [LEN_W-1:0]  widx;               // current word index
  logic [7:0]        fc;                 // flit within the current word
  logic [DW-1:0]     dsr;                // data shift register

  // top-insert shift: drop the bottom flit, slot the new flit at the MSB end.
  wire [(NA+1)*FLIT_W-1:0] addr_cat = {d_data, addr_sr};
  wire [(NL+1)*FLIT_W-1:0] len_cat  = {d_data, len_sr};

  // free-running stall phase (deterministic, like mem_pump_model)
  logic [1:0] ph;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) ph <= '0; else ph <= ph + 1'b1;
  wire rd_bubble = (ph == 2'd3);         // read source stalls
  wire wr_bubble = (ph == 2'd1);         // write sink stalls (offset)

  wire dn_acc = d_valid & d_ready;       // accepted downstream flit
  wire up_acc = u_valid & u_ready;       // accepted upstream flit
  wire last_word = (widx == wcnt - 1'b1);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= D_IDLE; is_wr <= 1'b0; addr_sr <= '0; len_sr <= '0;
      wcnt <= '0; widx <= '0; fc <= '0; dsr <= '0;
    end else begin
      case (state)
        D_IDLE: if (dn_acc) begin is_wr <= d_data[0]; fc <= '0; state <= D_ADDR; end
        // ---- ADDR / LEN: reassemble NA / NL flits, LSB flit first ----
        D_ADDR: if (dn_acc) begin
                  addr_sr <= addr_cat[FLIT_W +: NA*FLIT_W];
                  if (fc == NA_M1) begin fc <= '0; state <= D_LEN; end
                  else fc <= fc + 8'd1;
                end
        D_LEN:  if (dn_acc) begin
                  len_sr <= len_cat[FLIT_W +: NL*FLIT_W];
                  if (fc == NL_M1) begin
                    wcnt  <= len_cat[FLIT_W +: LEN_W];   // assembled, this flit incl.
                    widx <= '0; fc <= '0;
                    state <= is_wr ? D_WR : D_RDLD;
                  end else fc <= fc + 8'd1;
                end
        // ---- READ: load a word, shift it up the link LSB flit first ----
        D_RDLD: begin dsr <= xmem[base + widx]; fc <= '0; state <= D_RD; end
        D_RD: if (up_acc) begin
                dsr <= dsr >> FLIT_W;
                if (fc == NF_M1) begin
                  if (last_word) state <= D_IDLE;
                  else begin widx <= widx + 1'b1; state <= D_RDLD; end
                end else fc <= fc + 8'd1;
              end
        // ---- WRITE: assemble NF downstream flits, store the word ----
        D_WR: if (dn_acc) begin
                dsr <= {d_data, dsr[DW-1:FLIT_W]};
                if (fc == NF_M1) begin
                  xmem[base + widx] <= {d_data, dsr[DW-1:FLIT_W]};
                  fc <= '0;
                  if (last_word) state <= D_IDLE;
                  else widx <= widx + 1'b1;
                end else fc <= fc + 8'd1;
              end
        default: state <= D_IDLE;
      endcase
    end
  end

  // d_ready: ready for control flits always; for write data, stall on wr_bubble.
  assign d_ready = (state == D_IDLE) | (state == D_ADDR) | (state == D_LEN) |
                   ((state == D_WR) & ~wr_bubble);
  // u_valid: drive read data up the link, stalling on rd_bubble.
  assign u_valid = (state == D_RD) & ~rd_bubble;
  assign u_data  = dsr[FLIT_W-1:0];
endmodule
