"""Reuse with a Kalman box tracker instead of constant-velocity shifting (exploratory).

For skip-p schedules (run model M on every p-th frame, reuse in between) the reused boxes are
propagated by a per-class constant-velocity Kalman filter over (cx, cy, w, h) and their rates,
updated at every executed frame (greedy IoU >= 0.3 association, SORT-style; unmatched tracks are
dropped, unmatched detections start tracks). Compared with plain reuse and with the two-frame
constant-velocity shift of kitti_eval.Bench.extrapolated, on all 21 sequences and each half.
Usage: python run_kalman_reuse.py KITTI_ROOT CACHE OUT.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import Bench, CLASSES, iou_matrix, match
from run_p1 import run, pmap

Q, R = np.diag([1, 1, 1, 1, 4, 4, 1, 1]) * 1.0, np.diag([4, 4, 9, 9]) * 1.0
F1 = np.eye(8); F1[:4, 4:] = np.eye(4)
Hm = np.zeros((4, 8)); Hm[:4, :4] = np.eye(4)


def to_z(b): return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])
def to_b(z): return np.array([z[0] - z[2] / 2, z[1] - z[3] / 2, z[0] + z[2] / 2, z[1] + z[3] / 2])


class Track:
    def __init__(self, b):
        self.x = np.r_[to_z(b), np.zeros(4)]; self.P = np.diag([10, 10, 10, 10, 100, 100, 25, 25]).astype(float)

    def predict(self, dt):
        F = np.eye(8); F[:4, 4:] = np.eye(4) * dt
        return F @ self.x, F @ self.P @ F.T + Q * dt

    def update(self, b, dt):
        x, P = self.predict(dt)
        S = Hm @ P @ Hm.T + R; K = P @ Hm.T @ np.linalg.inv(S)
        self.x = x + K @ (to_z(b) - Hm @ x); self.P = (np.eye(8) - K @ Hm) @ P


def kalman_outputs(B, s, m, p, c):
    """Per frame (boxes, scores) for class c under skip-p with Kalman propagation."""
    cid = CLASSES[c]; tracks = []; last_t = None; out = []; cur = None
    for t in range(B.n[s]):
        if t % p == 0:
            b, sc, cl = B.det[s, m][t]; k = cl == cid; b, sc = b[k], sc[k]
            dt = (t - last_t) if last_t is not None else 1
            hi = sc >= 0.25; hb = b[hi]
            pred = np.array([to_b(tr.predict(dt)[0]) for tr in tracks]) if tracks else np.zeros((0, 4))
            assign = {}
            if len(pred) and len(hb):
                iou = iou_matrix(hb, pred)[0]
                for i in np.argsort(-iou.max(1)):
                    j = int(np.argmax(iou[i]))
                    if iou[i, j] >= 0.3 and j not in assign.values():
                        assign[i] = j
            new = []
            for i, bb in enumerate(hb):
                if i in assign: tr = tracks[assign[i]]; tr.update(bb, dt)
                else: tr = Track(bb)
                new.append(tr)
            tracks = new; last_t = t; cur = (b, sc, hi)
            out.append((b, sc))
        else:
            b, sc, hi = cur; dt = t - last_t
            bb = b.copy()
            idx = np.where(hi)[0]
            for n_, i in enumerate(idx):
                bb[i] = to_b(tracks[n_].predict(dt)[0])
            out.append((bb, sc))
    return out


def main(root, cache, outp):
    seqs = [f'{i:04d}' for i in range(21)]
    B = Bench(root, cache, seqs, decode_ms=0, gate_ms=0, models=['m', 'x'])
    res = {}
    for m in ('m', 'x'):
        for p in (2, 3, 4):
            per_k = {}
            for s in seqs:
                per_k[s] = {}
                for c in CLASSES:
                    o = kalman_outputs(B, s, m, p, c); g = B.gt[s][c]
                    rs = [match(o[t][0], o[t][1], g[t][0], g[t][1], g[t][2]) for t in range(B.n[s])]
                    per_k[s][c] = (np.concatenate([r[0] for r in rs]), np.concatenate([r[1] for r in rs]), sum(r[2] for r in rs))
            acts = lambda s: [m if t % p == 0 else None for t in range(B.n[s])]
            per_r, _ = run(B, seqs, acts, False, False); per_c, _ = run(B, seqs, acts, False, True)
            fx, _ = run(B, seqs, lambda s: [m] * B.n[s], False, False)
            row = {}
            for name, ss in (('all', seqs), ('H1', seqs[:11]), ('H2', seqs[11:])):
                row[name] = {'fixed': pmap(fx, ss)[0], 'reuse': pmap(per_r, ss)[0], 'cv': pmap(per_c, ss)[0], 'kalman': pmap(per_k, ss)[0]}
            res[f'skip-{m}-{p}'] = row
            print(m, p, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in row.items()}, flush=True)
    json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
