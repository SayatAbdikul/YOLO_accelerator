//============================================================================
// sram_sp.sv — generic synchronous-read SRAM model (the on-chip buffer macro).
//
// Behavioral stand-in for an OpenRAM / DFFRAM single-clock SRAM bank with a
// REGISTERED read port (read latency = RD_LAT cycles) and an independent write
// port (1W1R; the "1rw1r"-class macros of doc 02 §3.2 that let the DMA fill a
// buffer while the array reads it). Read data for the address presented on
// cycle T appears RD_LAT cycles later. There is NO write-to-read forwarding: a
// read of an address being written the same cycle returns the OLD contents —
// the behaviour of the hardened macro, and what the address generators assume.
//
// This is the buffer primitive behind IBUF (winform reads it via RD_LAT-aware
// pipelining), WBUF (weight tiles), and the physical ABUF bank. The synthesis /
// PnR flow swaps this module for the hardened macro; the registered-read timing
// is identical, so the RTL stays bit-exact with the numpy oracle. In sim the
// array `mem` is loaded by hierarchical $readmemh (or, the realistic path, by
// streaming words through the write port — exercised by the DMA testbench).
//============================================================================
module sram_sp #(
  parameter int DW     = 128,            // data width (bits per word)
  parameter int AW     = 12,             // address width  => DEPTH = 1<<AW
  parameter int RD_LAT = 1,              // registered-read latency (>= 1)
  parameter int DEPTH  = (1 << AW)
)(
  input  logic           clk,
  // ---- write port (1 word/cycle when we) ----
  input  logic           we,
  input  logic [AW-1:0]  waddr,
  input  logic [DW-1:0]  wdata,
  // ---- read port (registered; rdata = mem[raddr issued RD_LAT cycles ago]) ----
  input  logic           re,
  input  logic [AW-1:0]  raddr,
  output logic [DW-1:0]  rdata
);
  // Storage. Loaded by $readmemh(.., dut...mem) in sim or by the write port.
  logic [DW-1:0] mem [0:DEPTH-1];

  always @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
  end

  // RD_LAT-stage registered read pipeline. re gates the capture (clock-gate /
  // power hook); when low the pipeline holds. Usage ties re high while streaming.
  logic [DW-1:0] rd_pipe [0:RD_LAT-1];
  integer s;
  always @(posedge clk) begin
    if (re) rd_pipe[0] <= mem[raddr];
    for (s = 1; s < RD_LAT; s = s + 1) rd_pipe[s] <= rd_pipe[s-1];
  end
  assign rdata = rd_pipe[RD_LAT-1];
endmodule
