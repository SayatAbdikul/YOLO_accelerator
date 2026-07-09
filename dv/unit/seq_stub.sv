//============================================================================
// seq_stub.sv — DV stand-in for `seq`, used by tb_ctrl_kick to exercise the
// control plane (csr + kick_fsm + desc_loader + desc_ram) WITHOUT pulling in the
// full Phase-3 datapath. It mirrors seq's descriptor-walk contract exactly:
//   * on `start`, sweep desc_idx = 0,1,2,... reading desc_rec combinationally;
//   * stop at the record whose LAST_LAYER flag (rec[111]) is set;
//   * pulse all_done for one cycle.
// It also snoops each visited record into `seen[]` so the TB can confirm the
// loaded desc_ram contents are exactly what the sequencer would consume.
// NOT synthesized; argus_ctrl instantiates the REAL seq (lint-proven).
//============================================================================
module seq_stub #(
  parameter int IDXW     = 8,
  parameter int REC_BITS = 384,
  parameter int MAXREC   = 64
)(
  input  logic                clk,
  input  logic                rst_n,
  input  logic                start,
  output logic                busy,
  output logic                all_done,
  output logic [IDXW-1:0]     desc_idx,
  input  logic [REC_BITS-1:0] desc_rec
);
  localparam logic [1:0] S_IDLE = 2'd0, S_RUN = 2'd1, S_DONE = 2'd2;
  logic [1:0]      st;
  logic [IDXW-1:0] idx;

  // snoop of every record the walk visited (TB checks against golden)
  logic [REC_BITS-1:0] seen [0:MAXREC-1];
  integer              nseen;

  wire last_layer = desc_rec[111];

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; idx <= '0; nseen <= 0;
    end else begin
      case (st)
        S_IDLE: if (start) begin idx <= '0; nseen <= 0; st <= S_RUN; end
        S_RUN:  begin
                  seen[idx] <= desc_rec;
                  nseen <= nseen + 1;
                  if (last_layer) st <= S_DONE;
                  else idx <= idx + 1'b1;
                end
        S_DONE: st <= S_IDLE;
        default: st <= S_IDLE;
      endcase
    end
  end

  assign desc_idx = idx;
  assign busy     = (st != S_IDLE);
  assign all_done = (st == S_DONE);
endmodule
