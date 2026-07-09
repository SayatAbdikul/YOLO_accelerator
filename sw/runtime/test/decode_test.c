//============================================================================
// decode_test.c — host driver for the decode/NMS firmware on the nano_yolo
// two-head config (refnet.py): head_s 8x8 stride 4, head_l 16x16 stride 2,
// 3 anchors, 2 classes. Reads each head's INT8 CHW tensor from a file, runs
// argus_detect, prints kept boxes ("x1 y1 x2 y2 score cls"). gen_check.py
// diffs this against decode.py.
//   usage: decode_test head_s.bin scale_s head_l.bin scale_l
//============================================================================
#include "../argus_decode.h"
#include <stdio.h>
#include <stdlib.h>

#define NUM_CLASSES 2
#define NUM_ANCHORS 3
#define HEAD_CH     (NUM_ANCHORS * (5 + NUM_CLASSES))   // 21
#define HS_HW (8 * 8)
#define HL_HW (16 * 16)

static const double ANCH_S[NUM_ANCHORS][2] = {{8, 10}, {12, 16}, {20, 24}};
static const double ANCH_L[NUM_ANCHORS][2] = {{4, 5}, {6, 8}, {10, 12}};

static int8_t hs[HEAD_CH * HS_HW];
static int8_t hl[HEAD_CH * HL_HW];

static int load(const char *path, int8_t *buf, int n) {
  FILE *f = fopen(path, "rb");
  if (!f) { perror("fopen"); return -1; }
  size_t got = fread(buf, 1, n, f);
  fclose(f);
  if (got != (size_t)n) { fprintf(stderr, "short read %s: %zu != %d\n", path, got, n); return -1; }
  return 0;
}

int main(int argc, char **argv) {
  if (argc != 5) { fprintf(stderr, "usage: %s head_s.bin scale_s head_l.bin scale_l\n", argv[0]); return 2; }
  if (load(argv[1], hs, sizeof hs)) return 2;
  if (load(argv[3], hl, sizeof hl)) return 2;
  double scale_s = atof(argv[2]), scale_l = atof(argv[4]);

  argus_head_t heads[2] = {
    { .data = hs, .scale = scale_s, .H = 8,  .W = 8,  .num_anchors = NUM_ANCHORS,
      .anchors = ANCH_S, .stride = 4.0, .num_classes = NUM_CLASSES },
    { .data = hl, .scale = scale_l, .H = 16, .W = 16, .num_anchors = NUM_ANCHORS,
      .anchors = ANCH_L, .stride = 2.0, .num_classes = NUM_CLASSES },
  };

  static argus_box_t out[ARGUS_NMS_MAX];
  int k = argus_detect(heads, 2, 0.25, 0.45, out, ARGUS_NMS_MAX);
  for (int i = 0; i < k; i++)
    printf("%.6f %.6f %.6f %.6f %.8f %d\n",
           out[i].x1, out[i].y1, out[i].x2, out[i].y2, out[i].score, out[i].cls);
  return 0;
}
