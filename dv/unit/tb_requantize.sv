//============================================================================
// tb_requantize.sv — pin the requantize unit bit-exact against the golden
// requant formula (== argus.ops.requantize_per_channel) over realistic
// per-channel (acc, bias, mant, n, z_out) vectors. Run from repo root.
//============================================================================
module tb_requantize import argus_pkg::*; ();

  logic signed [ACC_W-1:0]  acc;
  logic signed [BIAS_W-1:0] bias;
  logic signed [MANT_W-1:0] mant;
  logic        [N_W-1:0]    n;
  logic signed [31:0]       z_out;
  logic signed [7:0]        q_out;
  logic                     ovf;

  requantize dut (.*);

  localparam int MAXV = 20000;
  logic [31:0] counts [0:7];
  logic [31:0] acc_v [0:MAXV-1], bias_v[0:MAXV-1], mant_v[0:MAXV-1];
  logic [31:0] n_v   [0:MAXV-1], z_v   [0:MAXV-1], out_v [0:MAXV-1];
  int nq, i, errors;

  initial begin
    errors = 0;
    $readmemh("dv/unit/vectors/counts.hex", counts);
    nq = counts[3];

    $readmemh("dv/unit/vectors/rq_acc.hex",  acc_v);
    $readmemh("dv/unit/vectors/rq_bias.hex", bias_v);
    $readmemh("dv/unit/vectors/rq_mant.hex", mant_v);
    $readmemh("dv/unit/vectors/rq_n.hex",    n_v);
    $readmemh("dv/unit/vectors/rq_zout.hex", z_v);
    $readmemh("dv/unit/vectors/rq_out.hex",  out_v);

    for (i = 0; i < nq; i++) begin
      acc   = $signed(acc_v[i]);
      bias  = $signed(bias_v[i]);
      mant  = $signed(mant_v[i]);
      n     = n_v[i][N_W-1:0];
      z_out = $signed(z_v[i]);
      #1;
      if (q_out !== $signed(out_v[i][7:0])) begin
        errors++;
        if (errors <= 8)
          $display("  RQ i=%0d acc=%h bias=%h mant=%h n=%0d z=%0d got=%0d exp=%0d ovf=%b",
                   i, acc_v[i], bias_v[i], mant_v[i], n, $signed(z_v[i]),
                   q_out, $signed(out_v[i][7:0]), ovf);
      end
    end

    if (errors == 0) $display("TB tb_requantize: PASS (%0d vectors)", nq);
    else             $display("TB tb_requantize: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
