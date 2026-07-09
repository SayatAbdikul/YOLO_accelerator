//============================================================================
// abuf.sv — INT32 accumulator banks (doc 02 §1, §3.1).
//
// The 16x16 array computes one (kernel-tap × input-channel-tile) GEMM per pass;
// a real conv's reduction is Cin·K², spread over NPASS = K² · ceil(Cin/16)
// passes. ABUF holds the running INT32 conv accumulator for every spatial
// position in the output tile and sums the per-pass column-vectors in place —
// so partial sums never leave the chip (output-stationary accumulation):
//
//     pass 0 (first):   bank[lane][pos] <= din[lane]               (clear)
//     pass 1..NPASS-1:  bank[lane][pos] <= bank[lane][pos]+din[lane](accumulate)
//
// One write port (the array's deskewed column-sum stream, one position/cycle)
// and one combinational read port (the drain into requantize). Within a pass
// acc_addr is unique per cycle (positions stream 0..P-1), so there is no
// read/write hazard; the same position only recurs in the next pass, P+ cycles
// later. Modelled as a flop array here (functional + lint); physical design
// maps it to a 1R1W OpenRAM / DFFRAM bank (doc 02 §3.2 — ~8 KB, Tn×Th·Tw INT32).
//============================================================================
module abuf
  import argus_pkg::*;
#(
  parameter int NLANES = ARRAY_N,        // output-channel lanes (array columns)
  parameter int PMAX   = 128,            // max positions per output tile (8KB/16/4)
  parameter int AW     = $clog2(PMAX)    // position-address width
)(
  input  logic                    clk,
  input  logic                    rst_n,
  // accumulate (write) port: 1 position/cycle from the array's column-sum stream
  input  logic                    acc_en,
  input  logic                    acc_first,    // 1 => clear (first pass); 0 => add
  input  logic [AW-1:0]           acc_addr,     // position index
  input  logic [NLANES*ACC_W-1:0] din_vec,      // INT32 column-sum per lane
  // read port (combinational): drain a position to requantize
  input  logic [AW-1:0]           rd_addr,
  output logic [NLANES*ACC_W-1:0] dout_vec
);
  localparam int LC = ACC_W;             // module-local (generate-scope part-select)

  logic signed [ACC_W-1:0] bank [0:NLANES-1][0:PMAX-1];

  integer l;
  // 1W accumulate: per-lane read-modify-write. No reset on the array (SRAM has
  // none); acc_first initialises every position on the first pass.
  always @(posedge clk) begin
    if (acc_en) begin
      for (l = 0; l < NLANES; l = l + 1) begin
        if (acc_first) bank[l][acc_addr] <= $signed(din_vec[l*LC +: LC]);
        else           bank[l][acc_addr] <= bank[l][acc_addr]
                                            + $signed(din_vec[l*LC +: LC]);
      end
    end
  end

  // 1R combinational read for the drain
  genvar g;
  generate
    for (g = 0; g < NLANES; g = g + 1) begin : g_rd
      assign dout_vec[g*LC +: LC] = bank[g][rd_addr];
    end
  endgenerate
endmodule
