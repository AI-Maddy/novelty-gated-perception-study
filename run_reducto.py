"""Reducto-style on-camera frame filtering as a baseline (exploratory; added after the
pre-registered tests, reported separately from them).

Reducto (Li et al., SIGCOMM 2020) sends a frame to the detector only when a cheap low-level
feature difference against the last sent frame exceeds a threshold; filtered frames reuse the
last result. Thresholds are chosen per video segment from an offline profile so that a target
accuracy is met. Our re-implementation, on the cached YOLOv8 detections:

* Features (on grey frames at 1/4 resolution, Gaussian-blurred): pixel (share of pixels whose
  absolute difference exceeds 21), area (share of the frame covered by the contours of the
  thresholded, dilated difference), edge (share of pixels where the Canny edge maps differ).
* Accuracy for profiling, as in Reducto, is agreement with the unfiltered pipeline: per-frame F1
  (IoU >= 0.5, score >= 0.4, Car and Person) between the output and fresh detections of the same model.
* Segments of SEG frames; the first frame of each segment is always sent.
* Mode "target": for each tuning segment and feature, the largest threshold whose mean F1 meets
  the target (0.95 / 0.90 / 0.80). Online, a test segment's histogram of consecutive-frame
  differences is looked up among the tuning segments (k nearest neighbours, k=5) and the most
  conservative (smallest) neighbour threshold is used. The feature is chosen on the tuning split
  (most frames filtered while meeting the target).
* Mode "budget": one static (feature, threshold) per budget, chosen on the tuning split by mAP
  under a cost of 25 / 40 / 60 % of always-x, exactly like test T2 of the pre-registration; it is
  compared with the best content-blind schedule chosen the same way, with a sequence bootstrap.

Every frame is charged the measured feature cost; sent frames are charged the model latency.
Usage: python run_reducto.py KITTI_ROOT CACHE REDUCTO_FRAMES.npz LATENCY.json P1_RESULT.json OUT_DIR --fold A|B
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cv2.setNumThreads(1)
SEG, PIX_T, K = 20, 21, 5
TARGETS = (0.95, 0.90, 0.80)
BUDGETS = (0.25, 0.40, 0.60)
_KER = np.ones((5, 5), np.uint8)


def prep(name, g):
    g = cv2.GaussianBlur(g, (5, 5), 0)
    return cv2.Canny(g, 101, 255) if name == 'edge' else g


def d_pixel(a, b):
    return float(np.mean(cv2.absdiff(a, b) > PIX_T))


def d_area(a, b):
    m = cv2.dilate((cv2.absdiff(a, b) > PIX_T).astype(np.uint8), _KER, iterations=2)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return float(sum(cv2.contourArea(c) for c in cs) / m.size)


def d_edge(a, b):
    return float(np.mean(a != b))


FEATURES = {'pixel': d_pixel, 'area': d_area, 'edge': d_edge}


class Filter:
    def __init__(self, frames, seq):
        self.P = {n: None for n in FEATURES}; self.frames = frames
        self.start = {f'{s:04d}': int(np.where(seq == s)[0][0]) for s in np.unique(seq)}
        self.memo = {}

    def prepped(self, n):
        if self.P[n] is None:
            self.P[n] = np.stack([prep(n, g) for g in self.frames])
        return self.P[n]

    def diff(self, n, i, j):
        k = (n, i, j)
        v = self.memo.get(k)
        if v is None:
            P = self.prepped(n); v = FEATURES[n](P[i], P[j]); self.memo[k] = v
        return v

    def consecutive(self, n, s, N):
        g0 = self.start[s]
        return np.array([0.0] + [self.diff(n, g0 + t - 1, g0 + t) for t in range(1, N)])

    def actions(self, n, s, N, thetas, model):
        """thetas: one threshold per segment of sequence s."""
        g0 = self.start[s]; acts = []; last = 0
        for t in range(N):
            if t % SEG == 0 or self.diff(n, g0 + last, g0 + t) > thetas[t // SEG]:
                acts.append(model); last = t
            else:
                acts.append(None)
        return acts


def f1_frame(B, s, m, src, t, memo):
    from kitti_eval import iou_matrix
    k = (s, m, src, t)
    if k in memo: return memo[k]
    tp = fp = fn = 0
    for c in (2, 0):
        b0, s0, c0 = B.det[s, m][src]; b1, s1, c1 = B.det[s, m][t]
        a = b0[(c0 == c) & (s0 >= 0.4)]; f = b1[(c1 == c) & (s1 >= 0.4)]
        if len(a) and len(f):
            iou = iou_matrix(a, f)[0]; used = set(); hit = 0
            for i in np.argsort(-iou.max(1)):
                j = int(np.argmax(np.where([q not in used for q in range(len(f))], iou[i], -1)))
                if iou[i, j] >= 0.5 and j not in used: used.add(j); hit += 1
            tp += hit; fp += len(a) - hit; fn += len(f) - hit
        else:
            fp += len(a); fn += len(f)
    v = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    memo[k] = v
    return v


def main():
    from kitti_eval import Bench, MODELS
    from run_p1 import run, pmap, boot_diff, blind_policies
    ap = argparse.ArgumentParser()
    for x in ('root', 'cache', 'frames', 'latency', 'p1', 'out'): ap.add_argument(x)
    ap.add_argument('--fold', default='A'); ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    seqs = [f'{i:04d}' for i in range(21)]
    tune, test = (seqs[:11], seqs[11:]) if a.fold == 'A' else (seqs[11:], seqs[:11])
    lat = json.load(open(a.latency))
    B = Bench(a.root, a.cache, seqs, decode_ms=lat['decode_ms'], gate_ms=0.0)
    for s in seqs:
        for m in MODELS:
            B.ms[s, m] = np.full(B.n[s], lat['model_ms'][m])
    z = np.load(a.frames)
    F = Filter(z['frames'], z['seq']); feat_ms = dict(zip([str(x) for x in z['feat_names']], z['feat_ms'].tolist()))
    p1 = json.load(open(a.p1)); table = {r['name']: r for r in p1['table']}
    xcost = {'tune': table['fixed-x']['tune']['ms'], 'test': table['fixed-x']['test']['ms']}
    t0 = time.time(); f1memo = {}

    def evaluate(n, thetas_of, model, ss):
        """thetas_of(s, nseg) -> thresholds. Returns per-seq results, mean cost, send rate."""
        acts = {s: F.actions(n, s, B.n[s], thetas_of(s, (B.n[s] + SEG - 1) // SEG), model) for s in ss}
        per, cost = run(B, ss, lambda s: acts[s], False, False)
        cost = cost + feat_ms[n]
        sent = np.mean(np.concatenate([[x is not None for x in acts[s]] for s in ss]))
        return per, float(cost.mean()), float(sent), acts

    # threshold grids from the tuning split's consecutive-difference distribution
    grid = {}
    for n in FEATURES:
        d = np.concatenate([F.consecutive(n, s, B.n[s])[1:] for s in tune])
        grid[n] = np.unique(np.quantile(d, np.linspace(0, 0.995, 24)))
    print('grids ready', round(time.time() - t0), 's', flush=True)
    res = {'fold': a.fold, 'tune': tune, 'test': test, 'seg': SEG, 'feat_ms': feat_ms, 'model_ms': lat['model_ms'],
           'grid': {n: g.tolist() for n, g in grid.items()}}

    # ---------------- mode "budget": static feature + threshold, compared like T2
    rows = []
    for model in ('s', 'm', 'l', 'x'):
        for n in FEATURES:
            for th in grid[n]:
                r = {'model': model, 'feature': n, 'theta': float(th)}
                for sp, ss in (('tune', tune), ('test', test)):
                    per, c, sent, _ = evaluate(n, lambda s, k, th=th: [th] * k, model, ss)
                    r[sp] = {'map': pmap(per, ss)[0], 'ms': c, 'sent': sent}
                rows.append(r)
        print('budget grid', model, round(time.time() - t0), 's', flush=True)
    blind = blind_policies()
    budget = []
    for frac in BUDGETS:
        ok = [r for r in rows if r['tune']['ms'] <= frac * xcost['tune']]
        rb = max(ok, key=lambda r: r['tune']['map'])
        okb = [t for t in table.values() if t['family'] == 'blind' and t['tune']['ms'] <= frac * xcost['tune']]
        bb = max(okb, key=lambda r: r['tune']['map'])
        per_r, _, _, _ = evaluate(rb['feature'], lambda s, k: [rb['theta']] * k, rb['model'], test)
        name = bb['name']; cv = name.endswith('-cv'); fn = blind[name[:-3] if cv else name]
        per_b, _ = run(B, test, lambda s: fn(B.n[s]), False, cv)
        lo, hi = boot_diff(per_r, per_b, test, a.boot, rng)
        budget.append({'budget': frac, 'reducto': rb, 'blind': {'name': name, 'test': bb['test']},
                       'reducto_cost_frac': rb['test']['ms'] / xcost['test'], 'blind_cost_frac': bb['test']['ms'] / xcost['test'],
                       'diff': rb['test']['map'] - bb['test']['map'], 'ci95': [lo, hi], 'win': lo > 0})
        print('budget', frac, budget[-1]['diff'], [lo, hi], flush=True)
    res['budget'] = budget; res['budget_rows'] = rows

    # ---------------- mode "target": per-segment thresholds from a kNN lookup into the tuning profile
    target = []
    for model in ('m', 'x'):
        for n in FEATURES:
            edges = np.quantile(np.concatenate([F.consecutive(n, s, B.n[s])[1:] for s in tune]), np.linspace(0, 1, 11))
            def key(s, k0):
                d = F.consecutive(n, s, B.n[s])[k0 * SEG + 1:(k0 + 1) * SEG]
                h = np.histogram(np.clip(d, edges[0], edges[-1]), edges)[0].astype(float)
                return h / max(h.sum(), 1)
            prof_keys, prof_best = [], {al: [] for al in TARGETS}
            for s in tune:
                N = B.n[s]; g0 = F.start[s]
                for k0 in range((N + SEG - 1) // SEG):
                    ts = range(k0 * SEG, min(N, (k0 + 1) * SEG))
                    prof_keys.append(key(s, k0)); acc = []
                    for th in grid[n]:
                        last, f = ts[0], []
                        for t in ts:
                            if t != ts[0] and F.diff(n, g0 + last, g0 + t) <= th: f.append(f1_frame(B, s, model, last, t, f1memo))
                            else: last = t; f.append(1.0)
                        acc.append(np.mean(f))
                    for al in TARGETS:
                        okk = [th for th, v in zip(grid[n], acc) if v >= al]
                        prof_best[al].append(max(okk) if okk else -1.0)
            prof_keys = np.array(prof_keys)
            for al in TARGETS:
                pb = np.array(prof_best[al])
                def thetas(s, nseg, pb=pb):
                    out = []
                    for k0 in range(nseg):
                        dd = np.abs(prof_keys - key(s, k0)).sum(1)
                        out.append(float(pb[np.argsort(dd)[:K]].min()))
                    return out
                r = {'model': model, 'feature': n, 'target': al}
                for sp, ss in (('tune', tune), ('test', test)):
                    per, c, sent, acts = evaluate(n, thetas, model, ss)
                    fs = [f1_frame(B, s, model, ([i for i in range(t + 1) if acts[s][i] is not None][-1]), t, f1memo)
                          for s in ss for t in range(B.n[s])]
                    r[sp] = {'map': pmap(per, ss)[0], 'ms': c, 'cost_frac': c / xcost[sp], 'sent': sent, 'f1_vs_full': float(np.mean(fs))}
                target.append(r)
                print('target', model, n, al, r['test'], round(time.time() - t0), 's', flush=True)
    # feature choice on the tuning split: fewest frames sent while meeting the target
    chosen = []
    for model in ('m', 'x'):
        for al in TARGETS:
            c = [r for r in target if r['model'] == model and r['target'] == al]
            ok = [r for r in c if r['tune']['f1_vs_full'] >= al] or c
            chosen.append(min(ok, key=lambda r: r['tune']['sent']))
    res['target'] = target; res['target_chosen'] = chosen
    # content-blind reference at the same test cost: best blind policy (test map) with test cost <= Reducto's
    for r in chosen:
        okb = [t for t in table.values() if t['family'] == 'blind' and t['test']['ms'] <= r['test']['ms']]
        bb = max(okb, key=lambda t: t['test']['map']) if okb else None
        r['blind_same_cost'] = bb and {'name': bb['name'], 'map': bb['test']['map'], 'ms': bb['test']['ms']}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f'reducto_fold{a.fold}.json'), 'w'), indent=1)
    print(json.dumps({'budget': [{k: v for k, v in b.items() if k != 'reducto'} | {'reducto': {k: b['reducto'][k] for k in ('model', 'feature', 'theta')}} for b in budget],
                      'chosen': chosen}, indent=1, default=float))
    print('total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
