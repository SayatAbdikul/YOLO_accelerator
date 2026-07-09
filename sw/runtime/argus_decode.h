//============================================================================
// argus_decode.h — Phase-4 step 4.4b firmware: detection-head decode + NMS.
//
// C (PicoRV32) port of the Phase-1 reference oracle sw/argus/decode.py. It runs
// in firmware AFTER the accelerator has produced the INT8 head tensors; it turns
// them into final boxes. Decision D9: decode/NMS is software, not hardware.
//
// The chip emits each head as an INT8 tensor + a per-tensor dequant `scale`; the
// firmware dequantizes (val = (double)int8 * scale) and then runs EXACTLY the
// decode.py math. All math is double precision to track numpy's float64 oracle.
//
// Layout contract (matches decode.py's head.reshape(A, 5+C, H, W) on a
// (1, A*(5+C), H, W) tensor) — CHW, channel-major:
//   data[ ((a*(5+C) + fld)*H + gy)*W + gx ]
//   fld: 0=tx 1=ty 2=tw 3=th 4=obj 5..(5+C-1)=class logits.
//
// Box decode (per anchor a=(aw,ah), cell (gy,gx)):
//   bx=(sigmoid(tx)+gx)*stride   by=(sigmoid(ty)+gy)*stride
//   bw=aw*exp(clip(tw,-10,10))   bh=ah*exp(clip(th,-10,10))
//   score = sigmoid(obj) * max_c sigmoid(cls_c);  cls = argmax_c cls_c
//   keep if score > conf_thresh  ->  box [bx-bw/2, by-bh/2, bx+bw/2, by+bh/2]
// NMS is per-class greedy (suppress same-class IoU>=iou_thresh); output sorted
// by score descending. Allocation-free (caller supplies the box buffer).
//============================================================================
#ifndef ARGUS_DECODE_H
#define ARGUS_DECODE_H

#include <stdint.h>

// Max boxes argus_nms can process in one call (post-confidence-gate candidates).
// Keeps its scratch buffers off the (small) PicoRV32 stack.
#define ARGUS_NMS_MAX 512

typedef struct {
  double x1, y1, x2, y2;   // corner box, input-pixel coords
  double score;            // obj * best-class confidence
  int    cls;              // class id (argmax)
} argus_box_t;

typedef struct {
  const int8_t  *data;          // INT8 head tensor, CHW (see layout above)
  double         scale;         // dequant: value = data[idx] * scale
  int            H, W;          // head spatial grid
  int            num_anchors;
  const double (*anchors)[2];   // [num_anchors][2] = (w, h)
  double         stride;        // input_size / grid
  int            num_classes;
} argus_head_t;

// Decode one head, APPENDING surviving candidate boxes to boxes[nboxes..].
// Returns the new total count (clamped to max_boxes).
int argus_decode_head(const argus_head_t *h, double conf_thresh,
                      argus_box_t *boxes, int nboxes, int max_boxes);

// Per-class greedy NMS in place. After return, boxes[0..ret) are the kept boxes
// sorted by score descending. (decode.py nms semantics.)
int argus_nms(argus_box_t *boxes, int n, double iou_thresh);

// Full post-processing: decode every head then NMS. Returns kept count; the
// kept boxes (score-desc) are in out[0..ret) (clamped to max_out).
int argus_detect(const argus_head_t *heads, int num_heads,
                 double conf_thresh, double iou_thresh,
                 argus_box_t *out, int max_out);

#endif // ARGUS_DECODE_H
