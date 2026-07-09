//============================================================================
// tb_abuf.sv — drive the INT32 accumulator bank over NPASS passes (one
// position/cycle each) and check the in-place accumulation:
//     bank[lane][pos] == sum_pass din[pass][pos][lane]
// with pass 0 clearing (acc_first) and the rest adding. Vectors from
// dv/export_vectors.py (ab_din / ab_exp). Run from repo root.
//============================================================================
module tb_abuf import argus_pkg::*; ();
  localparam int NLANES = 16;
  localparam int PMAX   = 128;
  localparam int AW     = $clog2(PMAX);
  localparam int MAXP   = 128;
  localparam int MAXPASS = 32;

  logic clk = 0;
  always #5 clk = ~clk;
  logic rst_n;

  logic                    acc_en, acc_first;
  logic [AW-1:0]           acc_addr, rd_addr;
  logic [NLANES*ACC_W-1:0] din_vec, dout_vec;

  abuf #(.NLANES(NLANES), .PMAX(PMAX)) dut (
    .clk(clk), .rst_n(rst_n),
    .acc_en(acc_en), .acc_first(acc_first), .acc_addr(acc_addr), .din_vec(din_vec),
    .rd_addr(rd_addr), .dout_vec(dout_vec));

  logic [31:0] counts [0:15];
  logic [31:0] din_mem [0:MAXPASS*MAXP*NLANES-1];
  logic [31:0] exp_mem [0:MAXP*NLANES-1];
  int NPASS, P, errors, pass, p, lane;
  logic signed [ACC_W-1:0] got, expv;

  initial begin
    errors = 0; acc_en = 0; acc_first = 0; acc_addr = 0; rd_addr = 0; din_vec = 0;
    $readmemh("dv/unit/vectors/counts.hex", counts);
    NPASS = counts[11]; P = counts[12];
    $readmemh("dv/unit/vectors/ab_din.hex", din_mem);
    $readmemh("dv/unit/vectors/ab_exp.hex", exp_mem);

    rst_n = 0; @(negedge clk); @(negedge clk); rst_n = 1;

    // accumulate every pass, one position per cycle (pass 0 clears)
    for (pass = 0; pass < NPASS; pass = pass + 1)
      for (p = 0; p < P; p = p + 1) begin
        for (lane = 0; lane < NLANES; lane = lane + 1)
          din_vec[lane*ACC_W +: ACC_W] = din_mem[(pass*P + p)*NLANES + lane];
        acc_en = 1; acc_first = (pass == 0); acc_addr = p[AW-1:0];
        @(negedge clk);
      end
    acc_en = 0;

    // read back every position, check bank == sum over passes
    for (p = 0; p < P; p = p + 1) begin
      rd_addr = p[AW-1:0];
      #1;                                  // settle the combinational read
      for (lane = 0; lane < NLANES; lane = lane + 1) begin
        got  = $signed(dout_vec[lane*ACC_W +: ACC_W]);
        expv = $signed(exp_mem[p*NLANES + lane]);
        if (got !== expv) begin
          errors = errors + 1;
          if (errors <= 8) $display("  ABUF p=%0d lane=%0d got=%0d exp=%0d", p, lane, got, expv);
        end
      end
    end

    if (errors == 0) $display("TB tb_abuf: PASS (%0d passes x %0d pos x %0d lanes)", NPASS, P, NLANES);
    else             $display("TB tb_abuf: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
