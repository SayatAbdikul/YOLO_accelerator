//============================================================================
// tb_secondary.sv — verify the secondary-op compute blocks bit-exact vs the
// numpy oracle (dv/export_vectors.py):
//   maxpool_win   vs argus.ops.maxpool_int8 (window max, INT8_MIN padding)
//   eltwise_add   vs argus.ops.eltwise_add_int8 (TFLite scale-aligned add)
//   concat_rescale vs one lane of argus.ops.concat_rescale (MBQM rescale)
// Run from repo root.
//============================================================================
module tb_secondary import argus_pkg::*; ();
  localparam int W       = 25;
  localparam int MAXEC   = 8192;       // eltwise / concat test count bound
  localparam int MAXMPW  = 25*2048;    // maxpool window-entry bound

  // ---- DUT A: maxpool_win ----
  logic [W*ACT_W-1:0]      mp_win;
  logic signed [ACT_W-1:0] mp_y;
  maxpool_win #(.W(W)) u_mp (.win(mp_win), .y(mp_y));

  // ---- DUT B: eltwise_add ----
  logic signed [7:0]  ea_a, ea_b, ea_y;
  logic signed [31:0] ea_za, ea_zb, ea_zo, ea_am, ea_bm, ea_om, ea_ash, ea_bsh, ea_osh;
  eltwise_add u_ea (.a_code(ea_a), .b_code(ea_b), .za(ea_za), .zb(ea_zb), .zo(ea_zo),
                    .a_mant(ea_am), .b_mant(ea_bm), .o_mant(ea_om),
                    .a_sh(ea_ash), .b_sh(ea_bsh), .o_sh(ea_osh), .y(ea_y));

  // ---- DUT C: concat_rescale ----
  logic signed [7:0]  cc_x, cc_y;
  logic signed [31:0] cc_zin, cc_zout, cc_mant, cc_sh;
  concat_rescale u_cc (.x_code(cc_x), .z_in(cc_zin), .z_out(cc_zout),
                       .mant(cc_mant), .shift(cc_sh), .y(cc_y));

  logic [31:0] counts [0:15];
  logic [31:0] mpw [0:MAXMPW-1], mpm [0:2047];
  logic [31:0] eaa[0:MAXEC-1], eab[0:MAXEC-1], eza[0:MAXEC-1], ezb[0:MAXEC-1], ezo[0:MAXEC-1];
  logic [31:0] eam[0:MAXEC-1], ebm[0:MAXEC-1], eom[0:MAXEC-1];
  logic [31:0] eash[0:MAXEC-1], ebsh[0:MAXEC-1], eosh[0:MAXEC-1], eout[0:MAXEC-1];
  logic [31:0] ccx[0:MAXEC-1], cczi[0:MAXEC-1], cczo[0:MAXEC-1], ccm[0:MAXEC-1], ccs[0:MAXEC-1], cco[0:MAXEC-1];
  int NMP, NEA, NCC, i, w, errors;

  initial begin
    errors = 0; mp_win = 0;
    ea_a=0; ea_b=0; ea_za=0; ea_zb=0; ea_zo=0; ea_am=0; ea_bm=0; ea_om=0; ea_ash=0; ea_bsh=0; ea_osh=0;
    cc_x=0; cc_zin=0; cc_zout=0; cc_mant=0; cc_sh=0;
    $readmemh("dv/unit/vectors/counts.hex", counts);
    NMP = counts[7]; NEA = counts[8]; NCC = counts[9];

    // ---- maxpool ----
    $readmemh("dv/unit/vectors/mp_win.hex", mpw);
    $readmemh("dv/unit/vectors/mp_max.hex", mpm);
    for (i = 0; i < NMP; i = i + 1) begin
      for (w = 0; w < W; w = w + 1) mp_win[w*ACT_W +: ACT_W] = mpw[i*W + w][ACT_W-1:0];
      #1;
      if (mp_y !== $signed(mpm[i][ACT_W-1:0])) begin
        errors = errors + 1;
        if (errors <= 8) $display("  MAXPOOL i=%0d got=%0d exp=%0d", i, mp_y, $signed(mpm[i][7:0]));
      end
    end

    // ---- eltwise_add ----
    $readmemh("dv/unit/vectors/ea_a.hex", eaa);     $readmemh("dv/unit/vectors/ea_b.hex", eab);
    $readmemh("dv/unit/vectors/ea_za.hex", eza);    $readmemh("dv/unit/vectors/ea_zb.hex", ezb);
    $readmemh("dv/unit/vectors/ea_zo.hex", ezo);    $readmemh("dv/unit/vectors/ea_amant.hex", eam);
    $readmemh("dv/unit/vectors/ea_bmant.hex", ebm); $readmemh("dv/unit/vectors/ea_omant.hex", eom);
    $readmemh("dv/unit/vectors/ea_ash.hex", eash);  $readmemh("dv/unit/vectors/ea_bsh.hex", ebsh);
    $readmemh("dv/unit/vectors/ea_osh.hex", eosh);  $readmemh("dv/unit/vectors/ea_out.hex", eout);
    for (i = 0; i < NEA; i = i + 1) begin
      ea_a=$signed(eaa[i][7:0]); ea_b=$signed(eab[i][7:0]);
      ea_za=$signed(eza[i]); ea_zb=$signed(ezb[i]); ea_zo=$signed(ezo[i]);
      ea_am=$signed(eam[i]); ea_bm=$signed(ebm[i]); ea_om=$signed(eom[i]);
      ea_ash=$signed(eash[i]); ea_bsh=$signed(ebsh[i]); ea_osh=$signed(eosh[i]);
      #1;
      if (ea_y !== $signed(eout[i][7:0])) begin
        errors = errors + 1;
        if (errors <= 8) $display("  ELTADD i=%0d got=%0d exp=%0d", i, ea_y, $signed(eout[i][7:0]));
      end
    end

    // ---- concat_rescale ----
    $readmemh("dv/unit/vectors/cc_x.hex", ccx);     $readmemh("dv/unit/vectors/cc_zin.hex", cczi);
    $readmemh("dv/unit/vectors/cc_zout.hex", cczo); $readmemh("dv/unit/vectors/cc_mant.hex", ccm);
    $readmemh("dv/unit/vectors/cc_sh.hex", ccs);    $readmemh("dv/unit/vectors/cc_out.hex", cco);
    for (i = 0; i < NCC; i = i + 1) begin
      cc_x=$signed(ccx[i][7:0]); cc_zin=$signed(cczi[i]); cc_zout=$signed(cczo[i]);
      cc_mant=$signed(ccm[i]); cc_sh=$signed(ccs[i]);
      #1;
      if (cc_y !== $signed(cco[i][7:0])) begin
        errors = errors + 1;
        if (errors <= 8) $display("  CONCAT i=%0d got=%0d exp=%0d", i, cc_y, $signed(cco[i][7:0]));
      end
    end

    if (errors == 0)
      $display("TB tb_secondary: PASS (maxpool=%0d eltadd=%0d concat=%0d)", NMP, NEA, NCC);
    else
      $display("TB tb_secondary: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
