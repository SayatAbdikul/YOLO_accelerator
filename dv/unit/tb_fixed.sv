//============================================================================
// tb_fixed.sv — pin argus_pkg's srdhm/rdbpot/mbqm bit-exact against vectors
// exported from the numpy oracle (dv/export_vectors.py). Run from repo root.
//============================================================================
module tb_fixed;
  logic signed [31:0] sa, sb, srdhm_o;
  logic signed [31:0] rx, rexp, rdbpot_o;
  logic signed [31:0] mx, mmant, mshift, mbqm_o;

  fixed_wrap dut (.*);

  localparam int MAXV = 200000;
  logic [31:0] counts [0:7];
  logic [31:0] a_v [0:MAXV-1], b_v [0:MAXV-1], se_v [0:MAXV-1];
  logic [31:0] rx_v[0:MAXV-1], re_v[0:MAXV-1], ro_v[0:MAXV-1];
  logic [31:0] mx_v[0:MAXV-1], mm_v[0:MAXV-1], ms_v[0:MAXV-1], mo_v[0:MAXV-1];
  int ns, nr, nm, i, errors;

  initial begin
    errors = 0;
    $readmemh("dv/unit/vectors/counts.hex", counts);
    ns = counts[0]; nr = counts[1]; nm = counts[2];

    // ---- SRDHM ----
    $readmemh("dv/unit/vectors/srdhm_a.hex",   a_v);
    $readmemh("dv/unit/vectors/srdhm_b.hex",   b_v);
    $readmemh("dv/unit/vectors/srdhm_exp.hex", se_v);
    for (i = 0; i < ns; i++) begin
      sa = $signed(a_v[i]); sb = $signed(b_v[i]); #1;
      if (srdhm_o !== $signed(se_v[i])) begin
        errors++;
        if (errors <= 8) $display("  SRDHM  i=%0d a=%h b=%h got=%h exp=%h",
                                  i, a_v[i], b_v[i], srdhm_o, se_v[i]);
      end
    end

    // ---- RDBPOT ----
    $readmemh("dv/unit/vectors/rdbpot_x.hex",   rx_v);
    $readmemh("dv/unit/vectors/rdbpot_exp.hex", re_v);
    $readmemh("dv/unit/vectors/rdbpot_out.hex", ro_v);
    for (i = 0; i < nr; i++) begin
      rx = $signed(rx_v[i]); rexp = $signed(re_v[i]); #1;
      if (rdbpot_o !== $signed(ro_v[i])) begin
        errors++;
        if (errors <= 8) $display("  RDBPOT i=%0d x=%h e=%0d got=%h exp=%h",
                                  i, rx_v[i], re_v[i], rdbpot_o, ro_v[i]);
      end
    end

    // ---- MBQM ----
    $readmemh("dv/unit/vectors/mbqm_x.hex",     mx_v);
    $readmemh("dv/unit/vectors/mbqm_mant.hex",  mm_v);
    $readmemh("dv/unit/vectors/mbqm_shift.hex", ms_v);
    $readmemh("dv/unit/vectors/mbqm_out.hex",   mo_v);
    for (i = 0; i < nm; i++) begin
      mx = $signed(mx_v[i]); mmant = $signed(mm_v[i]); mshift = $signed(ms_v[i]); #1;
      if (mbqm_o !== $signed(mo_v[i])) begin
        errors++;
        if (errors <= 8) $display("  MBQM   i=%0d x=%h m=%h s=%0d got=%h exp=%h",
                                  i, mx_v[i], mm_v[i], $signed(ms_v[i]), mbqm_o, mo_v[i]);
      end
    end

    if (errors == 0)
      $display("TB tb_fixed: PASS (srdhm=%0d rdbpot=%0d mbqm=%0d)", ns, nr, nm);
    else
      $display("TB tb_fixed: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
