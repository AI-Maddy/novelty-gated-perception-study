"""Oracle bound for per-frame gating on the YOLOv8 ladder (exploratory).

An oracle that sees the ground truth picks, for every frame, the cheapest action whose output on
that frame is as good as the best available: reuse of the last executed result (no propagation),
or one of n, s, m, l, x. "As good" = the same per-frame score, TP - FP over Car and Pedestrian at
detector score >= 0.4 (IoU 0.5, KITTI moderate filter, ignore regions as in the AP evaluation).
A second oracle may not reuse (model choice only). These bound what any gate deciding per frame
from this ladder could reach; the pooled AP of the oracle policies is reported with their cost.
Also a budgeted oracle: frames are ranked by how much the best model beats the cheapest model,
and only the top share is escalated to the best model (the rest run n).
Usage: python run_oracle.py KITTI_ROOT CACHE LATENCY.json P1_RESULT_A.json P1_RESULT_B.json OUT.json
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import Bench, MODELS, CLASSES
from run_p1 import run, pmap


def frame_score(B, s, m, src, t):
    v = 0
    for c in CLASSES:
        sc, tp, _ = B.matched(s, m, src, t, c)
        k = sc >= 0.4
        v += int(tp[k].sum()) - int((~tp[k]).sum())
    return v


def main(root, cache, latp, pa, pb, out):
    seqs = [f'{i:04d}' for i in range(21)]
    lat = json.load(open(latp))
    B = Bench(root, cache, seqs, decode_ms=lat['decode_ms'], gate_ms=0.0)
    for s in seqs:
        for m in MODELS: B.ms[s, m] = np.full(B.n[s], lat['model_ms'][m])
    cost = lat['model_ms']
    acts_reuse, acts_model, gain = {}, {}, {}
    for s in seqs:
        ar, am, g = [], [], []; last = None
        for t in range(B.n[s]):
            sc = {m: frame_score(B, s, m, t, t) for m in MODELS}
            best = max(sc.values()); cheapest = min((m for m in MODELS if sc[m] == best), key=lambda m: cost[m])
            am.append(cheapest); g.append(best - sc['n'])
            if last is not None and frame_score(B, s, last[0], last[1], t) >= best:
                ar.append(None)
            else:
                ar.append(cheapest); last = (cheapest, t)
        acts_reuse[s], acts_model[s], gain[s] = ar, am, g
    res = {'halves': {}}
    for name, ss in (('H1', seqs[:11]), ('H2', seqs[11:])):
        xc = None; r = {}
        for key, A in (('oracle_reuse', acts_reuse), ('oracle_model', acts_model)):
            per, c = run(B, ss, lambda s: A[s], False, False)
            r[key] = {'map': pmap(per, ss)[0], 'ms': float(c.mean()),
                      'reused': float(np.mean([a is None for s in ss for a in A[s]])),
                      'mix': {m: float(np.mean([a == m for s in ss for a in A[s]])) for m in MODELS}}
        for m in MODELS:
            per, c = run(B, ss, lambda s: [m] * B.n[s], False, False); r[f'fixed-{m}'] = {'map': pmap(per, ss)[0], 'ms': float(c.mean())}
        xc = r['fixed-x']['ms']
        for v in r.values(): v['cost_frac'] = v['ms'] / xc
        # budgeted oracle: escalate the frames with the largest gain to their best model, n elsewhere
        allg = np.concatenate([gain[s] for s in ss])
        for frac in (0.05, 0.10, 0.20):
            k = max(1, int(frac * len(allg))); thr = np.sort(allg)[::-1][k - 1]
            A = {s: [acts_model[s][t] if gain[s][t] >= thr and gain[s][t] > 0 else 'n' for t in range(B.n[s])] for s in ss}
            per, c = run(B, ss, lambda s: A[s], False, False)
            r[f'oracle_escalate_{frac}'] = {'map': pmap(per, ss)[0], 'cost_frac': float(c.mean()) / xc,
                                            'escalated': float(np.mean([a != 'n' for s in ss for a in A[s]]))}
        res['halves'][name] = r
        print(name, json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != 'mix'} for k, v in r.items()}), flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:7])
