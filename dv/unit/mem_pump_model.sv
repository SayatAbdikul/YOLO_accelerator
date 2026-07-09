//============================================================================
// mem_pump_model.sv — behavioral DV model of the external memory behind the
// generic memory port (doc 02 §6). NOT synthesized: it stands in for the
// FPGA/MCU + PSRAM that holds the model + activations, and is exercised by the
// DMA testbenches. It is full-duplex over one backing array `xmem`:
//
//   • READ channel  (fill source): accepts one burst read request, then streams
//     `len` words from `xmem` starting at the requested address, inserting a
//     periodic bubble (rd_data_valid low 1-in-4) to prove dma_fill tolerates a
//     stalling source — the GPIO link runs slower than the core clock, so the
//     source WILL stall.
//   • WRITE channel (drain sink): accepts one burst write request, then absorbs
//     `len` words into `xmem`, deasserting wr_data_ready 1-in-4 (offset from the
//     read bubble) to prove dma_drain tolerates a stalling sink.
//
// The two channels are independent FSMs sharing `xmem`, so a testbench can
// DMA-fill from one region and DMA-drain back into another — a true off-chip
// round trip. `xmem` is loaded by hierarchical $readmemh from the testbench and
// read back hierarchically to check the drained result.
//============================================================================
module mem_pump_model #(
  parameter int DW     = 128,
  parameter int EXT_AW = 16,
  parameter int LEN_W  = 16,
  parameter int DEPTH  = 4096
)(
  input  logic              clk,
  input  logic              rst_n,
  // ---- READ channel (fill source) ----
  input  logic              rd_req_valid,
  output logic              rd_req_ready,
  input  logic [EXT_AW-1:0] rd_req_addr,
  input  logic [LEN_W-1:0]  rd_req_len,
  output logic              rd_data_valid,
  input  logic              rd_data_ready,
  output logic [DW-1:0]     rd_data,
  // ---- WRITE channel (drain sink) ----
  input  logic              wr_req_valid,
  output logic              wr_req_ready,
  input  logic [EXT_AW-1:0] wr_req_addr,
  input  logic [LEN_W-1:0]  wr_req_len,
  input  logic              wr_data_valid,
  output logic              wr_data_ready,
  input  logic [DW-1:0]     wr_data
);
  logic [DW-1:0] xmem [0:DEPTH-1];

  localparam logic IDLE = 1'b0, RUN = 1'b1;

  // ---- READ side: stream `len` words, bubble when phase==3 ----
  logic              st;
  logic [EXT_AW-1:0] base;
  logic [LEN_W-1:0]  idx, rem;
  logic [1:0]        phase;                 // free-running; bubble when phase==3
  wire bubble = (phase == 2'd3);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= IDLE; base <= '0; idx <= '0; rem <= '0; phase <= '0;
    end else case (st)
      IDLE: if (rd_req_valid) begin
              base <= rd_req_addr; rem <= rd_req_len; idx <= '0; phase <= '0; st <= RUN;
            end
      RUN: begin
        phase <= phase + 1'b1;
        if (rd_data_valid & rd_data_ready) begin   // accepted beat
          idx <= idx + 1'b1;
          rem <= rem - 1'b1;
          if (rem == 1) st <= IDLE;                // last word just accepted
        end
      end
      default: st <= IDLE;
    endcase
  end

  assign rd_req_ready  = (st == IDLE);
  assign rd_data_valid = (st == RUN) & ~bubble;
  assign rd_data       = xmem[base + idx];

  // ---- WRITE side: absorb `len` words, not-ready when wphase==1 (offset 1-in-4) ----
  logic              wst;
  logic [EXT_AW-1:0] wbase;
  logic [LEN_W-1:0]  widx, wrem;
  logic [1:0]        wphase;
  wire wbubble = (wphase == 2'd1);
  wire wbeat   = wr_data_valid & wr_data_ready;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wst <= IDLE; wbase <= '0; widx <= '0; wrem <= '0; wphase <= '0;
    end else case (wst)
      IDLE: if (wr_req_valid) begin
              wbase <= wr_req_addr; wrem <= wr_req_len; widx <= '0; wphase <= '0; wst <= RUN;
            end
      RUN: begin
        wphase <= wphase + 1'b1;
        if (wbeat) begin                           // accepted beat -> store
          xmem[wbase + widx] <= wr_data;
          widx <= widx + 1'b1;
          wrem <= wrem - 1'b1;
          if (wrem == 1) wst <= IDLE;              // last word just absorbed
        end
      end
      default: wst <= IDLE;
    endcase
  end

  assign wr_req_ready  = (wst == IDLE);
  assign wr_data_ready = (wst == RUN) & ~wbubble;
endmodule
