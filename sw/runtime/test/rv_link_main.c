//============================================================================
// rv_link_main.c — minimal (stdio-free) main used only to prove argus_decode
// links for a RISC-V firmware target: that exp/soft-float resolve via newlib
// libm. Not a functional test (gen_check.py does that on the host build).
//============================================================================
#include "../argus_decode.h"

static int8_t      head[21 * 16 * 16];
static argus_box_t out[ARGUS_NMS_MAX];
static const double anchors[3][2] = {{4, 5}, {6, 8}, {10, 12}};

int main(void) {
  argus_head_t h = { .data = head, .scale = 0.05, .H = 16, .W = 16,
                     .num_anchors = 3, .anchors = anchors, .stride = 2.0,
                     .num_classes = 2 };
  return argus_detect(&h, 1, 0.25, 0.45, out, ARGUS_NMS_MAX);
}
