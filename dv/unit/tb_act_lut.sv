//============================================================================
// tb_act_lut.sv — load a 256-entry LeakyReLU INT8 table, then sweep all 256
// input codes and check y == lut[x+128] bit-exact vs the exported table
// (== argus.ops.apply_lut). Run from repo root.
//============================================================================
module tb_act_lut import argus_pkg::*; ();
  logic clk = 0;
  always #5 clk = ~clk;

  logic               load_en;
  logic [7:0]         load_addr;
  logic signed [7:0]  load_data;
  logic signed [ACT_W-1:0] x, y;

  act_lut dut (.clk(clk), .load_en(load_en), .load_addr(load_addr),
               .load_data(load_data), .x(x), .y(y));

  logic [31:0] lut [0:255];
  int i, errors;

  initial begin
    errors = 0;
    load_en = 0; load_addr = 0; load_data = 0; x = 0;
    $readmemh("dv/unit/vectors/lut.hex", lut);

    // load the table
    for (i = 0; i < 256; i = i + 1) begin
      @(negedge clk);
      load_en = 1; load_addr = i[7:0]; load_data = lut[i][7:0];
    end
    @(negedge clk); load_en = 0;

    // sweep all codes: code x = i-128, expect lut[i]
    for (i = 0; i < 256; i = i + 1) begin
      x = i - 128;
      #1;
      if (y !== $signed(lut[i][7:0])) begin
        errors = errors + 1;
        if (errors <= 8) $display("  LUT x=%0d got=%0d exp=%0d", x, y, $signed(lut[i][7:0]));
      end
    end

    if (errors == 0) $display("TB tb_act_lut: PASS (256 codes)");
    else             $display("TB tb_act_lut: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
