//============================================================================
// tb_argus_nano.sv — Phase-4 M5 functional freeze: the REAL nano_yolo network
// driven through the autonomous HARDWARE PARAM STORE core (argus_core_pp), with
// the COMPILER-EMITTED stream and ZERO harness-driven sideband.
//
// This is the capstone of step 4.6: tb_argus_param proved the param store on a
// hand-built 6-layer subgraph; this proves it on the actual nano_yolo the Python
// compiler produces — same descriptors (shapes/tiles/flags), same packed weights,
// same per-layer PARAM BLOCKS and activation LUTs, byte-for-byte. The whole
// device image (input image + zeroed output regions + weights + params + LUTs +
// descriptor stream) is exported by dv/export_nano.py into one 128-bit-word hex
// file; the chip fetches everything over the io_link addressed by req_addr /
// lut_addr, exactly as silicon will.
//
// Two scenarios (one device image each):
//   nano    — the FULL 13-layer nano_yolo at 16x16 input. Every Tier-1 op runs
//             (3x3 & 1x1 conv, LeakyReLU, stride-2 maxpool, nearest upsample,
//             route/concat, residual add, two detection heads). conv1 has
//             P=256 > PMAX=128, so conv_seq spatial H-tiling is exercised through
//             the param-store core; every SECONDARY op stays <= PMAX (sec_seq has
//             no spatial tiling yet — that is a real RTL item beyond M5, which is
//             why the native 32x32 net, whose pool1/up1/cc1 reach P=256, is not
//             run end to end here).
//   nanobig — conv1 ALONE at 32x32 input -> P=1024 -> 8 H-tiles: large-P conv
//             tiling stress on the real compiler weights/params.
//
// PASS == every checked layer bit-exact vs the numpy golden, both scenarios.
// Addresses in the image are TB-LOCAL 128b-word addresses (the io_link is 16-bit
// word-addressed); all param/weight/LUT BYTES and descriptor FIELDS are the
// compiler's own output, unmodified. Run from repo root.
//============================================================================
module tb_argus_nano import argus_pkg::*; ();
  localparam int N      = 16;
  localparam int K      = 16;
  localparam int PMAX   = 128;
  localparam int IAW    = 12;
  localparam int COORD_W= 12;
  localparam int MAXPOS = 256;
  localparam int RD_LAT = 1;
  localparam int EXT_AW = 16;
  localparam int LEN_W  = 16;
  localparam int FLIT_W = 16;
  localparam int DWW    = N*ACT_W;            // 128
  localparam int WB_AW  = 11;
  localparam int OBAW   = 10;
  localparam int REC_BITS = 384;
  localparam int IDXW   = 8;
  localparam int NDESC  = 16;
  localparam int DEPTH  = 16384;               // >= largest device image (nano32 = 6629 words)
  localparam int ACTW   = ACT_W;
  localparam int GMAX   = 131072;             // golden array (nano48 full net = 102672 vals)

  localparam [31:0] R_CTRL=32'h00, R_STAT=32'h04, R_BASE=32'h08, R_CNT=32'h0C;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n;

  // ---- firmware native bus ----
  logic        mem_valid;
  logic [31:0] mem_addr, mem_wdata;
  logic [3:0]  mem_wstrb;
  logic        mem_ready;
  logic [31:0] mem_rdata;

  // ---- narrow link (core <-> device) ----
  logic              o_valid, i_ready, i_valid, o_ready;
  logic [FLIT_W-1:0] o_data, i_data;

  // ---- DUT debug selects (observability only) ----
  wire [IDXW-1:0] desc_idx;
  wire [11:0]     cur_oct;
  wire            sec_in, use_sec, busy, done;

  // ======== DUT: the autonomous param-store core ========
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

  // ======== off-chip device (PSRAM behind FPGA/MCU) ========
  io_link_dev #(.DW(DWW), .EXT_AW(EXT_AW), .LEN_W(LEN_W), .FLIT_W(FLIT_W), .DEPTH(DEPTH)) u_dev (
    .clk(clk), .rst_n(rst_n),
    .d_valid(o_valid), .d_data(o_data), .d_ready(i_ready),
    .u_valid(i_valid), .u_data(i_data), .u_ready(o_ready));

  // ======== exported tables ========
  logic [31:0] meta   [0:63];                 // [DBASE, NREC] then [outaddr,cout,P,goff]*NREC
  logic [31:0] golden [0:GMAX-1];             // per-layer int8 codes, layout c*P + p

  integer errors, lerr, cs, li, oct, p, j, ch;
  integer DBASE, NREC, oaddr, cout, P, goff, noct, timeout;
  logic [31:0] rd;
  logic [DWW-1:0] gotw;
  logic [7:0] gotb, expb;
  string casetag;

  // ======== perf instrumentation (observability only — does not gate PASS) ========
  // rst_n is asserted at the top of every scenario, so these reset-cleared
  // counters give a clean 0-based per-scenario measurement of the GO->DONE run.
  // Ground truth for sw/perf/cycle_model.py: total core cycles + link flit
  // traffic (each external word = NF data flits + per-burst control flits).
  integer cyc, dn_flits, up_flits, dn_data, up_data, cyc_go, cyc_done;
  integer prev_idx, lstamp, lrdstamp, lwrstamp;
  integer lcyc [0:NDESC-1];                    // per-layer cycle duration
  integer lrd  [0:NDESC-1];                    // per-layer read words (up_data/NF)
  integer lwr  [0:NDESC-1];                    // per-layer drain words (dn_data/NF)
  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin cyc<=0; dn_flits<=0; up_flits<=0; dn_data<=0; up_data<=0; end
    else begin
      cyc <= cyc + 1;
      if (o_valid & i_ready) dn_flits <= dn_flits + 1;   // any downstream flit
      if (i_valid & o_ready) up_flits <= up_flits + 1;   // any upstream flit
      if (o_valid & i_ready && (u_core.u_link.state == 3'd7)) dn_data <= dn_data + 1; // L_WR data
      if (i_valid & o_ready) up_data <= up_data + 1;      // upstream is read data only
    end
  // per-layer stamping: desc_idx advances when a layer completes
  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin prev_idx<=0; lstamp<=0; lrdstamp<=0; lwrstamp<=0; end
    else if (desc_idx != prev_idx[IDXW-1:0]) begin
      lcyc[prev_idx] <= cyc - lstamp;
      lrd [prev_idx] <= up_data - lrdstamp;
      lwr [prev_idx] <= dn_data - lwrstamp;
      lstamp <= cyc; lrdstamp <= up_data; lwrstamp <= dn_data;
      prev_idx <= {{(32-IDXW){1'b0}}, desc_idx};
    end

  // ---- firmware bus master ----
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
    errors=0;
    mem_valid=0; mem_addr=0; mem_wdata=0; mem_wstrb=0;
    rst_n=1;

    for (cs=0; cs<5; cs=cs+1) begin
      // ---- load the scenario's device image + golden/meta tables ----
      if (cs==0) begin
        $readmemh("dv/unit/vectors/nano_dev.hex",    u_dev.xmem);
        $readmemh("dv/unit/vectors/nano_meta.hex",   meta);
        $readmemh("dv/unit/vectors/nano_golden.hex", golden);
        casetag = "nano (16x16 full 13-layer net, conv1 H-tiled)";
      end else if (cs==1) begin
        $readmemh("dv/unit/vectors/nanobig_dev.hex",    u_dev.xmem);
        $readmemh("dv/unit/vectors/nanobig_meta.hex",   meta);
        $readmemh("dv/unit/vectors/nanobig_golden.hex", golden);
        casetag = "nanobig (32x32 conv1, P=1024 -> 8 H-tiles)";
      end else if (cs==2) begin
        $readmemh("dv/unit/vectors/nano32_dev.hex",    u_dev.xmem);
        $readmemh("dv/unit/vectors/nano32_meta.hex",   meta);
        $readmemh("dv/unit/vectors/nano32_golden.hex", golden);
        casetag = "nano32 (32x32 full 13-layer net; pool1/up1/cc1 sec H-tiled)";
      end else if (cs==3) begin
        $readmemh("dv/unit/vectors/nano48_dev.hex",    u_dev.xmem);
        $readmemh("dv/unit/vectors/nano48_meta.hex",   meta);
        $readmemh("dv/unit/vectors/nano48_golden.hex", golden);
        casetag = "nano48 (48x48 full net; sec tiling: partial/>2-tile/tiled-eltadd)";
      end else begin
        $readmemh("dv/unit/vectors/nano32w_dev.hex",    u_dev.xmem);
        $readmemh("dv/unit/vectors/nano32w_meta.hex",   meta);
        $readmemh("dv/unit/vectors/nano32w_golden.hex", golden);
        casetag = "nano32w (32x32 full net; sec ops FORCED 2-D W-tiling: pool1/up1/cc1 8x8 tiles, 2x2 grid)";
      end
      DBASE = meta[0]; NREC = meta[1];

      // ---- reset, then firmware configures + GO ----
      rst_n=0; @(negedge clk); @(negedge clk); rst_n=1; @(negedge clk);
      bwrite(R_BASE, DBASE);
      bwrite(R_CNT,  NREC);
      bwrite(R_CTRL, 32'h0000_0001);          // GO
      cyc_go = cyc;                            // perf: stamp the GO cycle

      // ---- poll STATUS until DONE (bit1) AND link idle (bit4) ----
      timeout=0; rd=0;
      while ((rd[1] !== 1'b1 || rd[4] === 1'b1) && timeout < 40000000) begin
        bread(R_STAT, rd);
        timeout=timeout+1;
      end
      cyc_done = cyc;                          // perf: stamp the DONE cycle
      if (rd[1] !== 1'b1) begin errors=errors+1; $display("  [%s] never reached DONE (timeout)", casetag); end
      if (rd[4] === 1'b1) begin errors=errors+1; $display("  [%s] link still busy at DONE (timeout)", casetag); end

      // ---- perf report (ground truth for the cycle model) ----
      lcyc[NREC-1] = cyc_done - lstamp;        // last layer never re-stamps desc_idx
      lrd [NREC-1] = up_data  - lrdstamp;
      lwr [NREC-1] = dn_data  - lwrstamp;
      $display("  [%s] PERF cyc=%0d (go=%0d done=%0d) dn_flits=%0d up_flits=%0d dn_data=%0d up_data=%0d rdwords=%0d wrwords=%0d",
               casetag, cyc_done-cyc_go, cyc_go, cyc_done, dn_flits, up_flits, dn_data, up_data, up_data/8, dn_data/8);
      for (li=0; li<NREC; li=li+1)
        $write("    L%0d:cyc=%0d,rd=%0d,wr=%0d", li, lcyc[li], lrd[li]/8, lwr[li]/8);
      $display("");

      // ---- check every drained layer region, lane by lane (cout may be < 16*noct) ----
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
              if (ch < cout) begin            // skip padding lanes of a partial oc-tile
                expb = golden[goff + ch*P + p][7:0];
                gotb = gotw[j*ACTW +: ACTW];
                if (gotb !== expb) begin
                  errors=errors+1; lerr=lerr+1;
                  if (lerr<=12)
                    $display("  [%s] layer%0d ch=%0d p=%0d got=%02h exp=%02h",
                             casetag, li, ch, p, gotb, expb);
                end
              end
            end
          end
      end
      if (lerr==0)
        $display("  [%s] OK — %0d layers bit-exact (params/weights/LUTs fetched over the link)", casetag, NREC);
    end

    if (errors==0)
      $display("TB tb_argus_nano: PASS (real nano_yolo through argus_core_pp: full 13-layer net + large-P conv tiling, compiler-emitted params, NO harness sideband)");
    else
      $display("TB tb_argus_nano: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
