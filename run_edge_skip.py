"""Edge-only skip gate with a two-frame skip (exploratory, post hoc).

If the Canny edge density in the ego-lane corridor of frame t is below a threshold, frame t and
frame t+1 are skipped and the last result is reused; otherwise the frame is processed, either by
a fixed model (n, s, m, x) or by tuned rule set B (YOLOv8n on every processed frame, YOLOv8m when
a person scored >= 0.2 and >= 25 px tall is in the ego lane while moving >= 1 m/s, YOLOv8s for one
in an adjacent lane). Thresholds: 2nd to 50th percentile of edge density over all frames.
Scored on all objects and on in-lane objects; compared with the equal-cost content-blind frontier;
the threshold is also selected on one half and reported on the other.
Usage: python run_edge_skip.py KITTI_ROOT CACHE SIGNALS.npz REDUCTO_FRAMES.npz LATENCY.json OUT_DIR
"""
import argparse, copy, json, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import Bench, MODELS
from run_p1 import run, pmap, blind_policies
import run_risk_gate as RG
from run_tuned_gate import grade

RULE_B = {'small': 'n', 'mid': 's', 'large': 'm', 'tau': 0.2, 'trigger': 'person', 'width': 0.6, 'hor': 0.47, 'adj': 2.0,
          'adj_escalate': True, 'v_min': 1.0, 'min_h': 25.0}
QS = (0, 2, 5, 10, 25, 50)


def acts_for(B, s, g0, edge, speed, thr, base):
    acts, skip_next = [], False
    for t in range(B.n[s]):
        if t > 0 and skip_next:
            acts.append(None); skip_next = False; continue
        if t > 0 and edge[g0 + t] < thr:
            acts.append(None); skip_next = True; continue
        if base == 'B':
            b, sc, cl = B.det[s, 'n'][t]; r = grade(b, sc, cl, abs(speed[g0 + t]), RULE_B)
            acts.append('n' if r == 0 else ('n', 's' if r == 1 else 'm'))
        else:
            acts.append(base)
    return acts


def main():
    ap = argparse.ArgumentParser()
    for x in ('root', 'cache', 'signals', 'frames', 'latency', 'out'): ap.add_argument(x)
    a = ap.parse_args()
    seqs = [f'{i:04d}' for i in range(21)]; halves = {'H1': seqs[:11], 'H2': seqs[11:]}
    lat = json.load(open(a.latency))
    z = np.load(a.frames); fr = z['frames']; seq_of = z['seq']
    start = {f'{s:04d}': int(np.where(seq_of == s)[0][0]) for s in np.unique(seq_of)}
    cv2.setNumThreads(1); m = RG.ego_mask(fr.shape[1:]); edge = np.zeros(len(fr), np.float32); ms = []
    for i, g in enumerate(fr):
        t = time.perf_counter(); e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 101, 255)
        edge[i] = float((e[m] > 0).mean()); ms.append(1000 * (time.perf_counter() - t))
    speed = np.load(a.signals)['oxts'][:, 0]
    thr = {q: (-1.0 if q == 0 else float(np.quantile(edge, q / 100))) for q in QS}
    out = {'edge_ms': float(np.mean(ms)), 'thresholds': thr, 'metrics': {}}
    for metric in ('all', 'lane'):
        B = Bench(a.root, a.cache, seqs, decode_ms=lat['decode_ms'], gate_ms=float(np.mean(ms)))
        for s in seqs:
            for mm in MODELS: B.ms[s, mm] = np.full(B.n[s], lat['model_ms'][mm])
        if metric == 'lane':
            for s in seqs:
                for c, per_f in B.gt[s].items():
                    for g in per_f:
                        off = (RG.lane_of((g[0][:, 0] + g[0][:, 2]) / 2, g[0][:, 3]) == 2) if len(g[0]) else np.zeros(0, bool)
                        g[1] = np.vstack([g[1], g[0][off]]); g[2] = np.append(g[2], np.zeros(off.sum(), bool)); g[0] = g[0][~off]
        bl = {h: [] for h in halves}
        for name, fn in blind_policies().items():
            for h, ss in halves.items():
                per, cost = run(B, ss, lambda s, fn=fn: fn(B.n[s]), False, False)
                bl[h].append((name, pmap(per, ss)[0], float(cost.mean())))
        xc = {h: next(c for n, _, c in bl[h] if n == 'fixed-x') for h in halves}
        rows = []
        for base in ('n', 's', 'm', 'x', 'B'):
            for q in QS:
                r = {'base': base, 'q': q, 'thr': thr[q]}
                for h, ss in halves.items():
                    acts = {s: acts_for(B, s, start[s], edge, speed, thr[q], base) for s in ss}
                    per, cost = run(B, ss, lambda s: acts[s], q > 0 or base == 'B', False)
                    mp, aps = pmap(per, ss); c = float(cost.mean())
                    ok = [(n, v) for n, v, cc in bl[h] if cc <= c * 1.0001]
                    fn_, fm = max(ok, key=lambda x: x[1]) if ok else (None, np.nan)
                    al = [x for s in ss for x in acts[s]]
                    r[h] = {'map': mp, 'ap_ped': aps[1], 'cost_frac': c / xc[h], 'skipped': float(np.mean([x is None for x in al])),
                            'frontier': fn_, 'frontier_map': fm, 'margin': mp - fm}
                rows.append(r)
                print(metric, base, q, {h: (round(r[h]['skipped'], 2), round(r[h]['cost_frac'], 3), round(r[h]['map'], 3), round(r[h]['margin'] * 100, 2)) for h in halves}, flush=True)
        sel = []
        for base in ('n', 's', 'm', 'x', 'B'):
            for tu, te in (('H1', 'H2'), ('H2', 'H1')):
                cand = [r for r in rows if r['base'] == base and r['q'] > 0]
                best = max(cand, key=lambda r: r[tu]['margin'])
                sel.append({'base': base, 'tune': tu, 'test': te, 'q': best['q'], 'tune_margin': best[tu]['margin'], 'test': best[te]})
        out['metrics'][metric] = {'rows': rows, 'selected': sel}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, 'edge_skip.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
