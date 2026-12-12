"""Descriptive diagnostics for P1 (not pre-registered): ladder accuracy on all 21 sequences, and
how often reuse misses an object as a function of reuse age and ego speed.
Usage: python diagnostics_p1.py KITTI_ROOT CACHE SIGNALS LATENCY OUT_JSON FIG_DIR"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import Bench, MODELS, CLASSES, flatten, average_precision
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

root, cache, sig, latp, out, fdir = sys.argv[1:7]
lat = json.load(open(latp)); seqs = [f'{i:04d}' for i in range(21)]
B = Bench(root, cache, seqs, lat['decode_ms'], lat['gate_ms']); S = np.load(sig)
res = {'ladder': {}, 'reuse_by_age': {}, 'reuse_by_speed': {}}
GFLOPS = {'n': 8.7, 's': 28.6, 'm': 78.9, 'l': 165.2, 'x': 257.8}   # ultralytics model cards, 640x640
for m in MODELS:
    per = {s: {c: flatten(v) for c, v in B.replay(s, [m] * B.n[s], gated=False)[0].items()} for s in seqs}
    aps = [average_precision(np.concatenate([per[s][c][0] for s in seqs]), np.concatenate([per[s][c][1] for s in seqs]),
                             sum(per[s][c][2] for s in seqs)) for c in CLASSES]
    res['ladder'][m] = {'ap_car': aps[0], 'ap_ped': aps[1], 'map': float(np.mean(aps)), 'gflops_640': GFLOPS[m],
                        'cpu_ms_mean': lat['model_ms'][m], 'cpu_ms_p99': lat['model_p99'][m]}
# reuse miss rate: x detections from t-k evaluated at t vs fresh x at t (conf >= 0.4, care objects)
speed = S['oxts'][:, 0]; g0 = {s: int(np.where(S['seq'] == int(s))[0][0]) for s in seqs}
rows = []
for s in seqs:
    for t in range(5, B.n[s]):
        fresh = sum(int(B.matched(s, 'x', t, t, c)[1][B.matched(s, 'x', t, t, c)[0] >= 0.4].sum()) for c in CLASSES)
        for k in range(1, 6):
            old = sum(int(B.matched(s, 'x', t - k, t, c)[1][B.matched(s, 'x', t - k, t, c)[0] >= 0.4].sum()) for c in CLASSES)
            rows.append((k, abs(speed[g0[s] + t]), fresh - old > 0, fresh, old))
R = np.array(rows, float)
for k in range(1, 6):
    m = R[:, 0] == k
    res['reuse_by_age'][k] = {'miss_rate': float(R[m, 2].mean()), 'recall_kept': float(R[m, 4].sum() / max(R[m, 3].sum(), 1))}
bins = [0, 0.5, 3, 6, 9, 12, 30]
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (R[:, 0] == 1) & (R[:, 1] >= lo) & (R[:, 1] < hi)
    res['reuse_by_speed'][f'{lo}-{hi}'] = {'frames': int(m.sum()), 'miss_rate': float(R[m, 2].mean()) if m.any() else None}
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1))
os.makedirs(fdir, exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
ks = range(1, 6); ax[0].plot(ks, [res['reuse_by_age'][k]['miss_rate'] for k in ks], 'o-', c='#4c78a8')
ax[0].set_xlabel('reuse age (frames at 10 Hz)'); ax[0].set_ylabel('frames missing >=1 object'); ax[0].set_ylim(0, 1)
lab = list(res['reuse_by_speed']); v = [res['reuse_by_speed'][l]['miss_rate'] or 0 for l in lab]
ax[1].bar(range(len(lab)), v, color='#54a24b'); ax[1].set_xticks(range(len(lab))); ax[1].set_xticklabels(lab, fontsize=7)
ax[1].set_xlabel('ego speed (m/s)'); ax[1].set_ylabel('miss rate, reuse age 1'); ax[1].set_ylim(0, 1)
fig.tight_layout(); fig.savefig(os.path.join(fdir, 'reuse_miss.pdf'))
