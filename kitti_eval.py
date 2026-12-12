"""Shared KITTI tracking evaluation for P1: ground truth, matching, pooled AP, and the
replay of per-frame policies over the cached detections of the YOLOv8 ladder.

A policy is a list of actions per frame: ('run', model) or ('reuse', None). Reuse returns
the detections of the last executed frame, evaluated against the current frame's ground
truth. Matching results are memoised per (model, source frame, target frame).
"""
import os
import numpy as np

MODELS = ['n', 's', 'm', 'l', 'x']
CLASSES = {'Car': 2, 'Pedestrian': 0}          # KITTI class -> COCO class id of the detector
IGNORE_TYPES = {'Car': {'Van', 'Truck', 'Tram', 'DontCare'},
                'Pedestrian': {'Person_sitting', 'Cyclist', 'DontCare'}}
MIN_H, MAX_OCC, MAX_TRUNC, IOU = 25.0, 1, 0.3, 0.5


def load_gt(root, seq, nframes):
    """Per frame and class: care boxes (G,4) and ignore boxes (I,4) + flag for DontCare (IoA rule)."""
    gt = {c: [[np.zeros((0, 4)), np.zeros((0, 4)), np.zeros(0, bool)] for _ in range(nframes)] for c in CLASSES}
    for line in open(os.path.join(root, 'training/label_02', f'{seq}.txt')):
        p = line.split()
        f, typ, trunc, occ = int(p[0]), p[2], float(p[3]), int(p[4])
        box = np.array([[float(v) for v in p[6:10]]])
        if f >= nframes:
            continue
        for c in CLASSES:
            g = gt[c][f]
            care = typ == c and box[0, 3] - box[0, 1] >= MIN_H and occ <= MAX_OCC and trunc <= MAX_TRUNC
            if care:
                g[0] = np.vstack([g[0], box])
            elif typ == c or typ in IGNORE_TYPES[c]:
                g[1] = np.vstack([g[1], box]); g[2] = np.append(g[2], typ == 'DontCare')
    return gt


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9), inter / (aa[:, None] + 1e-9)


def match(boxes, scores, care, ign, ign_dc):
    """Greedy match by score. Returns (scores, tp) of non-ignored detections and n_care."""
    keep = (boxes[:, 3] - boxes[:, 1]) >= MIN_H
    boxes, scores = boxes[keep], scores[keep]
    order = np.argsort(-scores); boxes, scores = boxes[order], scores[order]
    tp = np.zeros(len(boxes), bool); valid = np.ones(len(boxes), bool)
    if len(boxes):
        iou_c = iou_matrix(boxes, care)[0] if len(care) else np.zeros((len(boxes), 0))
        used = np.zeros(len(care), bool)
        if len(ign):
            iou_i, ioa_i = iou_matrix(boxes, ign)
            hit_ign = ((iou_i >= IOU) & ~ign_dc[None]) | ((ioa_i >= IOU) & ign_dc[None])
            hit_ign = hit_ign.any(1)
        else:
            hit_ign = np.zeros(len(boxes), bool)
        for i in range(len(boxes)):
            if iou_c.shape[1]:
                cand = np.where(~used, iou_c[i], -1)
                j = int(np.argmax(cand))
                if cand[j] >= IOU:
                    used[j] = True; tp[i] = True; continue
            if hit_ign[i]:
                valid[i] = False
    return scores[valid], tp[valid], len(care)


def average_precision(scores, tp, n_gt):
    if n_gt == 0:
        return np.nan
    o = np.argsort(-scores, kind='stable'); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(~tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


class Bench:
    """All cached data for a set of sequences plus memoised matching."""

    def __init__(self, root, cache, seqs, decode_ms, gate_ms, models=MODELS):
        self.root, self.seqs, self.decode_ms, self.gate_ms = root, seqs, decode_ms, gate_ms
        self.det, self.ms, self.gt, self.n = {}, {}, {}, {}
        for s in seqs:
            for m in models:
                z = np.load(os.path.join(cache, m, f'{s}.npz'))
                F = int(z['nframes']); fr = z['frame']
                order = np.argsort(fr, kind='stable')
                split = np.searchsorted(fr[order], np.arange(F + 1))
                b, sc, cl = z['boxes'][order], z['scores'][order], z['classes'][order]
                self.det[s, m] = [(b[split[i]:split[i + 1]], sc[split[i]:split[i + 1]], cl[split[i]:split[i + 1]])
                                  for i in range(F)]
                self.ms[s, m] = np.maximum(z['ms'] - decode_ms, 0.1)
                self.n[s] = F
            self.gt[s] = load_gt(root, s, self.n[s])
        self._memo = {}
        self.cv_ms = 0.05  # replaced by the measured box-propagation cost in run_p1.py

    def matched(self, s, m, src, dst, c):
        key = (s, m, src, dst, c)
        r = self._memo.get(key)
        if r is None:
            b, sc, cl = self.det[s, m][src]
            k = cl == CLASSES[c]
            g = self.gt[s][c][dst]
            r = match(b[k], sc[k], g[0], g[1], g[2])
            self._memo[key] = r
        return r

    def extrapolated(self, s, m1, e1, m0, e0, dst, c):
        """Reuse with constant-velocity box propagation: boxes of executed frame e1 (model m1) are matched
        greedily (IoU) to those of the previous executed frame e0 (model m0) and shifted by their
        per-frame displacement times (dst - e1). Unmatched boxes stay in place."""
        key = ('cv', s, m1, e1, m0, e0, dst, c)
        r = self._memo.get(key)
        if r is None:
            b1, s1, c1 = self.det[s, m1][e1]; k1 = (c1 == CLASSES[c]) & (s1 >= 0.05)
            b0, s0, c0 = self.det[s, m0][e0]; k0 = (c0 == CLASSES[c]) & (s0 >= 0.25)
            b1, s1, b0 = b1[k1].copy(), s1[k1], b0[k0]
            if len(b1) and len(b0) and e1 > e0:
                iou = iou_matrix(b1, b0)[0]
                j = iou.argmax(1); ok = iou[np.arange(len(b1)), j] >= 0.3
                v = (b1 - b0[j]) / (e1 - e0)
                b1[ok] += v[ok] * (dst - e1)
            g = self.gt[s][c][dst]
            r = match(b1, s1, g[0], g[1], g[2])
            self._memo[key] = r
        return r

    def replay(self, s, actions, gated=True, cv=False):
        """actions: list of model letter or None (reuse) per frame; a tuple (m1, m2) = cascade run of both,
        output of the last. Returns per-class (scores, tp, n_gt) lists and per-frame cost (ms)."""
        out = {c: [] for c in CLASSES}; cost = np.zeros(self.n[s]); last = None; prev = None
        for t, a in enumerate(actions):
            cst = self.gate_ms if gated else 0.0
            if a is None:
                src_m, src_f = last
                cost[t] = cst + (self.cv_ms if cv else 0.0)
                for c in CLASSES:
                    if cv and prev is not None:
                        out[c].append(self.extrapolated(s, src_m, src_f, prev[0], prev[1], t, c))
                    else:
                        out[c].append(self.matched(s, src_m, src_f, t, c))
                continue
            elif isinstance(a, tuple):
                cst += sum(self.ms[s, m][t] for m in a); src_m, src_f = a[-1], t; prev, last = last, (src_m, t)
            else:
                cst += self.ms[s, a][t]; src_m, src_f = a, t; prev, last = last, (a, t)
            cost[t] = cst
            for c in CLASSES:
                out[c].append(self.matched(s, src_m, src_f, t, c))
        return out, cost


def pooled_map(per_seq, seqs):
    """per_seq: {seq: {class: [(scores, tp, ngt), ...]}} -> (mAP, {class: AP})."""
    aps = {}
    for c in CLASSES:
        sc = np.concatenate([r[0] for s in seqs for r in per_seq[s][c]] or [np.zeros(0)])
        tp = np.concatenate([r[1] for s in seqs for r in per_seq[s][c]] or [np.zeros(0, bool)])
        ng = sum(r[2] for s in seqs for r in per_seq[s][c])
        aps[c] = average_precision(sc, tp, ng)
    return float(np.nanmean(list(aps.values()))), aps


def flatten(per_seq_c):
    sc = np.concatenate([r[0] for r in per_seq_c] or [np.zeros(0)])
    tp = np.concatenate([r[1] for r in per_seq_c] or [np.zeros(0, bool)])
    return sc, tp, sum(r[2] for r in per_seq_c)
