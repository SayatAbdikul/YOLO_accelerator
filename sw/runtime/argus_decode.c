//============================================================================
// argus_decode.c — detection-head decode + NMS firmware (port of decode.py).
// See argus_decode.h for the layout/semantics contract. Double precision to
// track the numpy float64 oracle; validated by sw/runtime/test/gen_check.py.
//============================================================================
#include "argus_decode.h"
#include <math.h>

static inline double argus_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

static double argus_iou(const argus_box_t *a, const argus_box_t *b) {
  double x1 = a->x1 > b->x1 ? a->x1 : b->x1;
  double y1 = a->y1 > b->y1 ? a->y1 : b->y1;
  double x2 = a->x2 < b->x2 ? a->x2 : b->x2;
  double y2 = a->y2 < b->y2 ? a->y2 : b->y2;
  double w = x2 - x1; if (w < 0.0) w = 0.0;
  double h = y2 - y1; if (h < 0.0) h = 0.0;
  double inter = w * h;
  double aa = (a->x2 - a->x1) * (a->y2 - a->y1);
  double ab = (b->x2 - b->x1) * (b->y2 - b->y1);
  double uni = aa + ab - inter;
  return uni > 0.0 ? inter / uni : 0.0;
}

int argus_decode_head(const argus_head_t *h, double conf_thresh,
                      argus_box_t *boxes, int nboxes, int max_boxes) {
  const int C = h->num_classes;
  const int F = 5 + C;
  const int HW = h->H * h->W;

  for (int a = 0; a < h->num_anchors; a++) {
    double aw = h->anchors[a][0], ah = h->anchors[a][1];
    const int8_t *ch = h->data + (a * F) * HW;   // first field plane for anchor a
    for (int gy = 0; gy < h->H; gy++) {
      for (int gx = 0; gx < h->W; gx++) {
        int p = gy * h->W + gx;                   // position within a plane
        double tx = ch[0 * HW + p] * h->scale;
        double ty = ch[1 * HW + p] * h->scale;
        double tw = ch[2 * HW + p] * h->scale;
        double th = ch[3 * HW + p] * h->scale;
        double ob = ch[4 * HW + p] * h->scale;

        if (tw < -10.0) tw = -10.0; else if (tw > 10.0) tw = 10.0;   // decode.py clip
        if (th < -10.0) th = -10.0; else if (th > 10.0) th = 10.0;

        // class argmax over logits (sigmoid is monotonic) — np.argmax: first max
        int cls = 0;
        int8_t bestq = ch[5 * HW + p];
        for (int c = 1; c < C; c++) {
          int8_t q = ch[(5 + c) * HW + p];
          if (q > bestq) { bestq = q; cls = c; }
        }
        double score = argus_sigmoid(ob) * argus_sigmoid((double)bestq * h->scale);
        if (!(score > conf_thresh)) continue;     // strict >, matches decode.py

        double bx = (argus_sigmoid(tx) + gx) * h->stride;
        double by = (argus_sigmoid(ty) + gy) * h->stride;
        double bw = aw * exp(tw);
        double bh = ah * exp(th);

        if (nboxes < max_boxes) {
          boxes[nboxes].x1 = bx - bw * 0.5;
          boxes[nboxes].y1 = by - bh * 0.5;
          boxes[nboxes].x2 = bx + bw * 0.5;
          boxes[nboxes].y2 = by + bh * 0.5;
          boxes[nboxes].score = score;
          boxes[nboxes].cls = cls;
        }
        nboxes++;
      }
    }
  }
  return nboxes < max_boxes ? nboxes : max_boxes;
}

int argus_nms(argus_box_t *b, int n, double iou_thr) {
  // process in global score-descending order; suppress later SAME-class boxes
  // with IoU>=thr. Per-class greedy == decode.py; global order => final output
  // already sorted by score desc (decode.py's closing sort).
  if (n <= 0) return 0;

  // static scratch (off the small PicoRV32 stack)
  static int          idx[ARGUS_NMS_MAX];
  static unsigned char sup[ARGUS_NMS_MAX];
  static argus_box_t   keep[ARGUS_NMS_MAX];

  // stable insertion sort of indices by score desc (ties keep input order)
  int m = n > ARGUS_NMS_MAX ? ARGUS_NMS_MAX : n;
  for (int i = 0; i < m; i++) idx[i] = i;
  for (int i = 1; i < m; i++) {
    int k = idx[i], j = i - 1;
    while (j >= 0 && b[idx[j]].score < b[k].score) { idx[j + 1] = idx[j]; j--; }
    idx[j + 1] = k;
  }

  for (int i = 0; i < m; i++) sup[i] = 0;

  int nk = 0;
  for (int ii = 0; ii < m; ii++) {
    int i = idx[ii];
    if (sup[i]) continue;
    keep[nk++] = b[i];
    for (int jj = ii + 1; jj < m; jj++) {
      int j = idx[jj];
      if (sup[j]) continue;
      if (b[j].cls == b[i].cls && argus_iou(&b[i], &b[j]) >= iou_thr) sup[j] = 1;
    }
  }
  for (int i = 0; i < nk; i++) b[i] = keep[i];
  return nk;
}

int argus_detect(const argus_head_t *heads, int num_heads,
                 double conf_thresh, double iou_thresh,
                 argus_box_t *out, int max_out) {
  int n = 0;
  for (int hh = 0; hh < num_heads; hh++)
    n = argus_decode_head(&heads[hh], conf_thresh, out, n, max_out);
  return argus_nms(out, n, iou_thresh);
}
