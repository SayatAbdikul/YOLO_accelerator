//============================================================================
// kick_fsm.sv — Phase-4 step 4.4b (part iii): run orchestration.
//
// Glues the firmware GO pulse to the two hardware phases of a run:
//   1. LOAD : pulse desc_loader.ld_start, wait ld_done (descriptors pulled over
//             io_link into desc_ram).
//   2. RUN  : pulse seq.start, wait seq.all_done (the sequencer walks the whole
//             descriptor stream and drives the datapath layer by layer).
// then emit a 1-cycle done_set so csr can latch sticky DONE for firmware to poll.
//
// All of ld_start / seq_start / done_set are exactly-1-cycle pulses (each driven
// by a single-cycle pass-through state), which is what the loader and seq sample.
//============================================================================
module kick_fsm (
  input  logic clk,
  input  logic rst_n,
  input  logic go,            // 1-cycle kick from csr
  // descriptor load handshake
  output logic ld_start,
  input  logic ld_done,
  // sequencer handshake
  output logic seq_start,
  input  logic seq_done,      // seq.all_done (1-cycle)
  // status
  output logic busy,
  output logic done_set       // 1-cycle: whole run complete
);
  localparam logic [2:0] K_IDLE = 3'd0, K_LD = 3'd1, K_LDW = 3'd2,
                         K_RUN  = 3'd3, K_RUNW = 3'd4, K_DN = 3'd5;
  logic [2:0] st;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) st <= K_IDLE;
    else case (st)
      K_IDLE:  if (go)       st <= K_LD;
      K_LD:                  st <= K_LDW;     // ld_start pulsed here
      K_LDW:   if (ld_done)  st <= K_RUN;
      K_RUN:                 st <= K_RUNW;    // seq_start pulsed here
      K_RUNW:  if (seq_done) st <= K_DN;
      K_DN:                  st <= K_IDLE;    // done_set pulsed here
      default:               st <= K_IDLE;
    endcase
  end

  assign ld_start  = (st == K_LD);
  assign seq_start = (st == K_RUN);
  assign done_set  = (st == K_DN);
  assign busy      = (st != K_IDLE);
endmodule
