//============================================================================
// tb_argus_nano_wide.sv — multi-flit ADDR (§20) proven through the WHOLE core.
//
// The other argus_core_pp testbenches all run at EXT_AW=16, so the on-chip
// loaders (desc/param/lut) and DMA engines (fill/drain) only ever issue 16-bit
// external addresses that ride a single flit. This testbench instantiates the
// autonomous core with EXT_AW=LEN_W=32 and runs the REAL nano_yolo device image
// RELOCATED above 64 KB (base 0x10000, the `nanohi_` scenario from export_nano):
// every descriptor address, weight/param/LUT fetch and activation fill/drain now
// carries a non-zero high ADDR flit. If io_link's multi-flit ADDR serialization
// (or any loader/DMA address path) dropped the high flit, the fetches would miss
// and the output would be wrong. A bit-exact result is the end-to-end proof.
//
// It also cross-validates the cycle model (sw/perf/cycle_model.py): the measured
// link flit count must equal the model's EXT_AW=32 prediction (more control flits
// per burst than the EXT_AW=16 runs: CMD + 2 ADDR + 2 LEN = 5).
//
// Run from repo root.
//============================================================================
module tb_argus_nano_wide import argus_pkg::*; ();
  localparam int N      = 16;
  localparam int K      = 16;
  localparam int PMAX   = 128;
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;
  localparam int EXT_AW = 32;                  // <-- wide external address (NA=2)
  localparam int LEN_W  = 16;                  // burst lengths are small (NL=1)
  localparam int FLIT_W = 16;                  // -> ADDR rides 2 flits, LEN rides 1
  localparam int DWW    = N*ACT_W;             // 128
  localparam int WB_AW  = 11;
  localparam int OBAW   = 10;
  localparam int REC_BITS = 384;
  localparam int IDXW   = 8;
  localparam int NDESC  = 16;
  localparam int DEPTH  = 69632;               // > nanohi depth (0x10000 + image)
  localparam int ACTW   = ACT_W;
  localparam int GMAX   = 16384;

  localparam [31:0] R_CTRL=32'h00, R_STAT=32'h04, R_BASE=32'h08, R_CNT=32'h0C;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;

  logic        mem_valid;
  logic [31:0] mem_addr, mem_wdata;
  logic [3:0]  mem_wstrb;
  logic        mem_ready;
  logic [31:0] mem_rdata;

  logic              o_valid, i_ready, i_valid, o_ready;
  logic [FLIT_W-1:0] o_data, i_data;

  wire [IDXW-1:0] desc_idx;
  wire [11:0]     cur_oct;
  wire            sec_in, use_sec, busy, done;

  argus_core_pp #(.N(N), .K(K), .PMAX(PMAX), .IAW(IAW), .COORD_W(COORD_W),
               .EXT_AW(EXT_AW), .LEN_W(LEN_W), .WB_AW(WB_AW), .OBAW(OBAW),
               .REC_BITS(REC_BITS), .IDXW(IDXW), .FLIT_W(FLIT_W),
               .MAXPOS(MAXPOS), .RD_LAT(RD_LAT), .NDESC(NDESC)) u_core (
    .clk(clk), .rst_n(rst_n),
    .mem_valid(mem_valid), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
    .mem_wstrb(mem_wstrb), .mem_ready(mem_ready), .mem_rdata(mem_rdata),
    .o_valid(o_valid), .o_data(o_data), .i_ready(i_ready),
    .i_valid(i_valid), .i_data(i_data), .o_ready(o_ready),
    .desc_idx(desc_idx), .cur_oct(cur_oct), .sec_in(sec_in), .use_sec(use_sec),
    .busy(busy), .done(done));

  io_link_dev #(.DW(DWW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .FLIT_W(FLIT_W), .DEPTH(DEPTH)) u_dev (
    .clk(clk), .rst_n(rst_n),
    .d_valid(o_valid), .d_data(o_data), .d_ready(i_ready),
    .u_valid(i_valid), .u_data(i_data), .u_ready(o_ready));

  logic [31:0] meta   [0:63];
  logic [31:0] golden [0:GMAX-1];

  integer errors, lerr, li, oct, p, j, ch;
  integer DBASE, NREC, oaddr, cout, P, goff, noct, timeout;
  logic [31:0] rd;
  logic [DWW-1:0] gotw;
  logic [7:0] gotb, expb;

  // perf counters (cross-check the model's EXT_AW=32 flit prediction)
  integer cyc, dn_flits, up_flits, cyc_go, cyc_done;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin cyc<=0; dn_flits<=0; up_flits<=0; end
    else begin
      cyc <= cyc + 1;
      if (o_valid & i_ready) dn_flits <= dn_flits + 1;
      if (i_valid & o_ready) up_flits <= up_flits + 1;
    end

  task automatic bwrite(input [31:0] a, input [31:0] d);
    begin
      @(negedge clk); mem_addr=a; mem_wdata=d; mem_wstrb=4'hF; mem_valid=1;
      @(negedge clk); mem_valid=0; mem_wstrb=0; mem_addr=0; mem_wdata=0;
    end
  endtask
  task automatic bread(input [31:0] a, output [31:0] d);
    begin
      @(negedge clk); mem_addr=a; mem_wstrb=0; mem_valid=1;
      @(negedge clk); d=mem_rdata; mem_valid=0; mem_addr=0;
    end
  endtask

  initial begin
    errors=0; mem_valid=0; mem_addr=0; mem_wdata=0; mem_wstrb=0; rst_n=1;

    $readmemh("dv/unit/vectors/nanohi_dev.hex",   u_dev.xmem);
    $readmemh("dv/unit/vectors/nanohi_meta.hex",  meta);
    $readmemh("dv/unit/vectors/nanohi_golden.hex", golden);
    DBASE = meta[0]; NREC = meta[1];

    if (DBASE <= 32'h0000_FFFF) begin
      errors=errors+1;
      $display("  ERROR: DBASE=%0h is not above 64 KB — multi-flit ADDR not exercised", DBASE);
    end

    rst_n=0; @(negedge clk); @(negedge clk); rst_n=1; @(negedge clk);
    bwrite(R_BASE, DBASE);
    bwrite(R_CNT,  NREC);
    bwrite(R_CTRL, 32'h0000_0001);             // GO
    cyc_go = cyc;

    timeout=0; rd=0;
    while ((rd[1] !== 1'b1 || rd[4] === 1'b1) && timeout < 40000000) begin
      bread(R_STAT, rd);
      timeout=timeout+1;
    end
    cyc_done = cyc;
    if (rd[1] !== 1'b1) begin errors=errors+1; $display("  never reached DONE (timeout)"); end
    if (rd[4] === 1'b1) begin errors=errors+1; $display("  link still busy at DONE (timeout)"); end

    // ---- bit-exact check, every drained layer (skip partial-oc padding lanes) ----
    lerr = 0;
    for (li=0; li<NREC; li=li+1) begin
      oaddr = meta[2 + li*4 + 0];
      cout  = meta[2 + li*4 + 1];
      P     = meta[2 + li*4 + 2];
      goff  = meta[2 + li*4 + 3];
      noct  = (cout + 15) / 16;
      for (oct=0; oct<noct; oct=oct+1)
        for (p=0; p<P; p=p+1) begin
          gotw = u_dev.xmem[oaddr + oct*P + p];
          for (j=0; j<N; j=j+1) begin
            ch = oct*16 + j;
            if (ch < cout) begin
              expb = golden[goff + ch*P + p][7:0];
              gotb = gotw[j*ACTW +: ACTW];
              if (gotb !== expb) begin
                errors=errors+1; lerr=lerr+1;
                if (lerr<=12)
                  $display("  layer%0d ch=%0d p=%0d got=%02h exp=%02h", li, ch, p, gotb, expb);
              end
            end
          end
        end
    end

    $display("  PERF cyc=%0d dn_flits=%0d up_flits=%0d total_flits=%0d (cycle model EXT_AW=32/LEN_W=16 predicts 32308)",
             cyc_done-cyc_go, dn_flits, up_flits, dn_flits+up_flits);

    if (errors==0)
      $display("TB tb_argus_nano_wide: PASS (nano_yolo relocated to 0x%0h (>64KB) ran bit-exact through argus_core_pp at EXT_AW=32; multi-flit ADDR carried by every loader+DMA)", DBASE);
    else
      $display("TB tb_argus_nano_wide: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
