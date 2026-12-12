"""Risk-tiered multi-gate policy (exploratory; suggested after the pre-registered tests).

Gate 1 (edges): Canny edge density inside a fixed ego-lane corridor of the image. If the
corridor is (nearly) empty, skip the frame and reuse the last result (at most MAX_AGE frames).
Gate 2 (small model): otherwise run the small model and grade what it sees, using the OXTS
forward speed of the ego vehicle:
  * object in the ego lane -> follow; object in an adjacent lane -> hold lane;
    pedestrian off the road -> low risk; person on the road while the car is stopped -> no risk:
    the small model's output is used.
  * cyclist (bicycle, or person overlapping a bicycle) in an adjacent lane while moving ->
    medium risk: escalate to the medium model.
  * person (or cyclist) in the ego lane while moving -> high risk: escalate to the large model.
KITTI has no lane annotations, so the lanes are fixed image-space corridors (a trapezoid from the
bottom centre of the image to the horizon and its two neighbours); an object is placed by the
bottom centre of its box. Every frame pays the measured edge cost; an escalated frame pays the
small and the escalation model and outputs the latter.

Compared, as the person-triggered gate, with the equal-cost content-blind frontier, a T2-style
budget selection, and a random control that applies the same actions to random frames.
Usage: python run_risk_gate.py KITTI_ROOT CACHE SIGNALS.npz REDUCTO_FRAMES.npz LATENCY.json P1_RESULT.json OUT_DIR --fold A|B
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import Bench, MODELS, iou_matrix
from run_p1 import run, pmap, boot_diff, blind_policies
from run_person_gate import path_ped_recall

W, H, HOR = 1242.0, 375.0, 0.47      # image size, horizon at 47 % of the height
MAX_AGE, STOP = 4, 1.0               # reuse cap (frames), "stopped" below 1 m/s
BUDGETS = (0.25, 0.40, 0.60)


def lane_of(x, y):
    """0 = ego lane, 1 = adjacent lane, 2 = off road / above horizon. Point in full-res pixels."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    f = (y - HOR * H) / ((1 - HOR) * H)               # 0 at horizon, 1 at the bottom edge
    half_ego = (0.03 + 0.17 * np.clip(f, 0, None)) * W  # ego lane half-width: 3 % -> 20 % of W
    d = np.abs(x - W / 2)
    out = np.where(d <= half_ego, 0, np.where(d <= 3 * half_ego, 1, 2))
    return np.where(f < 0, 2, out)


def ego_mask(shape):
    h, w = shape; m = np.zeros(shape, bool)
    for yy in range(h):
        y = (yy + 0.5) * H / h
        if y < HOR * H: continue
        xs = (np.arange(w) + 0.5) * W / w
        m[yy] = lane_of(xs, np.full(w, y)) == 0
    return m


def risk(b, sc, cl, speed, tau):
    """Returns 0 (no escalation), 1 (medium) or 2 (high)."""
    if len(b) == 0: return 0
    x = (b[:, 0] + b[:, 2]) / 2; y = b[:, 3]
    lanes = np.array([int(lane_of(xi, yi)) for xi, yi in zip(x, y)])
    person = (cl == 0) & (sc >= tau); bike = (cl == 1) & (sc >= tau)
    cyclist = bike.copy()
    if person.any() and bike.any():
        iou = iou_matrix(b[person], b[bike])[0]
        cyclist[np.where(person)[0][(iou > 0.1).any(1)]] = True
    moving = speed >= STOP
    if moving and ((person | cyclist) & (lanes == 0)).any(): return 2
    if moving and (cyclist & (lanes == 1)).any(): return 1
    return 0


def risk_actions(B, s, g0, edge, speed, small, mid, large, eth, tau):
    acts, age = [], 0
    for t in range(B.n[s]):
        if t > 0 and edge[g0 + t] < eth and age < MAX_AGE:
            acts.append(None); age += 1; continue
        age = 0
        b, sc, cl = B.det[s, small][t]
        r = risk(b, sc, cl, abs(speed[g0 + t]), tau)
        acts.append(small if r == 0 else (small, mid) if r == 1 else (small, large))
    return acts


def main():
    ap = argparse.ArgumentParser()
    for x in ('root', 'cache', 'signals', 'frames', 'latency', 'p1', 'out'): ap.add_argument(x)
    ap.add_argument('--fold', default='A'); ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--lane-metric', action='store_true',
                    help='score only objects in the ego and adjacent lane corridors (others become ignore regions)')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    seqs = [f'{i:04d}' for i in range(21)]
    tune, test = (seqs[:11], seqs[11:]) if a.fold == 'A' else (seqs[11:], seqs[:11])
    lat = json.load(open(a.latency))
    z = np.load(a.frames); fr = z['frames']; seq_of = z['seq']
    start = {f'{s:04d}': int(np.where(seq_of == s)[0][0]) for s in np.unique(seq_of)}
    # gate 1 cost: blur + Canny + masked density on one quarter-resolution frame, one thread
    cv2.setNumThreads(1); m = ego_mask(fr.shape[1:]); edge = np.zeros(len(fr), np.float32); ms = []
    for i, g in enumerate(fr):
        t = time.perf_counter()
        e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 101, 255)
        edge[i] = float((e[m] > 0).mean())
        ms.append(1000 * (time.perf_counter() - t))
    edge_ms = float(np.mean(ms))
    speed = np.load(a.signals)['oxts'][:, 0]
    B = Bench(a.root, a.cache, seqs, decode_ms=lat['decode_ms'], gate_ms=edge_ms)
    for s in seqs:
        for mm in MODELS:
            B.ms[s, mm] = np.full(B.n[s], lat['model_ms'][mm])
    p1 = json.load(open(a.p1)); table = {r['name']: r for r in p1['table']}
    blind = blind_policies(); t0 = time.time()
    if a.lane_metric:
        for s in seqs:
            for c, per_f in B.gt[s].items():
                for g in per_f:
                    lanes = lane_of((g[0][:, 0] + g[0][:, 2]) / 2, g[0][:, 3]) if len(g[0]) else np.zeros(0, int)
                    off = lanes == 2
                    g[1] = np.vstack([g[1], g[0][off]]); g[2] = np.append(g[2], np.zeros(off.sum(), bool)); g[0] = g[0][~off]
        table = {}   # re-score every content-blind schedule under the lane metric
        for name, fn in blind.items():
            for cv in ([False, True] if name.startswith('skip') else [False]):
                row = {'name': name + ('-cv' if cv else ''), 'family': 'blind'}
                for sp, ss in (('tune', tune), ('test', test)):
                    per, cost = run(B, ss, lambda s, fn=fn: fn(B.n[s]), False, cv)
                    mp, aps = pmap(per, ss)
                    row[sp] = {'map': mp, 'ap_car': aps[0], 'ap_ped': aps[1], 'ms': float(cost.mean())}
                table[row['name']] = row
        print('blind schedules re-scored', round(time.time() - t0), 's', flush=True)
    xc = {sp: table['fixed-x'][sp]['ms'] for sp in ('tune', 'test')}
    tune_edge = np.concatenate([edge[start[s]:start[s] + B.n[s]] for s in tune])
    eths = {'off': -1.0} | {f'q{q}': float(np.quantile(tune_edge, q / 100)) for q in (10, 25, 50)}
    rows, store = [], {}
    for small in ('n', 's'):
        for mid, large in (('s', 'm'), ('m', 'm'), ('m', 'l'), ('m', 'x'), ('l', 'x')):
            if MODELS.index(mid) <= MODELS.index(small): continue
            for tau in (0.25, 0.4):
                for ek, eth in eths.items():
                    name = f'risk-{small}{mid}{large}-{tau}-{ek}'
                    r = {'name': name, 'small': small, 'mid': mid, 'large': large, 'tau': tau, 'edge': ek, 'edge_thr': eth}
                    for sp, ss in (('tune', tune), ('test', test)):
                        acts = {s: risk_actions(B, s, start[s], edge, speed, small, mid, large, eth, tau) for s in ss}
                        per, cost = run(B, ss, lambda s: acts[s], True, False)
                        mp, aps = pmap(per, ss); al = [x for s in ss for x in acts[s]]
                        h = [path_ped_recall(B, s, [x if x is not None else small for x in acts[s]]) for s in ss]
                        r[sp] = {'map': mp, 'ap_car': aps[0], 'ap_ped': aps[1], 'ms': float(cost.mean()),
                                 'cost_frac': float(cost.mean()) / xc[sp], 'p99_ms': float(np.percentile(cost, 99)),
                                 'skipped': float(np.mean([x is None for x in al])),
                                 'medium': float(np.mean([isinstance(x, tuple) and x[1] == mid and mid != large for x in al])),
                                 'high': float(np.mean([isinstance(x, tuple) and x[1] == large for x in al])),
                                 'path_ped_recall_approx': sum(x[0] for x in h) / max(1, sum(x[1] for x in h))}
                        if sp == 'test': store[name] = (per, acts)
                    rows.append(r)
    print('evaluated', len(rows), round(time.time() - t0), 's', flush=True)
    res = {'fold': a.fold, 'tune': tune, 'test': test, 'edge_ms': edge_ms, 'edge_thresholds': eths, 'rows': rows}
    # equal-cost frontier (blind schedule chosen on the test data, which favours the blind side)
    bl = [t for t in table.values() if t['family'] == 'blind']
    for r in rows:
        ok = [b for b in bl if b['test']['ms'] <= r['test']['ms'] * 1.0001]
        if ok:
            bm = max(ok, key=lambda b: b['test']['map']); bp = max(ok, key=lambda b: b['test']['ap_ped'])
            r['frontier'] = {'blind_map': bm['test']['map'], 'blind_map_name': bm['name'],
                             'blind_ap_ped': bp['test']['ap_ped'], 'blind_ped_name': bp['name']}
    # budget selection as in T2
    comp = []
    for frac in BUDGETS:
        ok = [r for r in rows if r['tune']['ms'] <= frac * xc['tune']]
        if not ok: comp.append({'budget': frac, 'risk': None}); continue
        rp = max(ok, key=lambda r: r['tune']['map'])
        bb = max([t for t in bl if t['tune']['ms'] <= frac * xc['tune']], key=lambda r: r['tune']['map'])
        cv = bb['name'].endswith('-cv'); fn = blind[bb['name'][:-3] if cv else bb['name']]
        per_b, _ = run(B, test, lambda s: fn(B.n[s]), False, cv)
        lo, hi = boot_diff(store[rp['name']][0], per_b, test, a.boot, rng)
        comp.append({'budget': frac, 'risk': {'name': rp['name'], 'test': rp['test']},
                     'blind': {'name': bb['name'], 'map': bb['test']['map'], 'cost_frac': bb['test']['ms'] / xc['test']},
                     'diff': rp['test']['map'] - bb['test']['map'], 'ci95': [lo, hi], 'win': lo > 0})
        print('budget', frac, rp['name'], round(comp[-1]['diff'], 4), [round(lo, 4), round(hi, 4)], flush=True)
    res['budget'] = comp
    # random control: same actions, random frames
    ctrl = []
    sel = {c['risk']['name'] for c in comp if c['risk']}
    best = sorted([r for r in rows if 'frontier' in r], key=lambda r: r['frontier']['blind_map'] - r['test']['map'])[:3]
    for name in sorted(sel | {r['name'] for r in best}):
        per_g, acts = store[name]; r = next(x for x in rows if x['name'] == name); pers = []
        for seed in range(20):
            r2 = np.random.default_rng(2000 + seed)
            def shuf(s):
                x = acts[s][1:]; idx = r2.permutation(len(x)); return [acts[s][0]] + [x[i] for i in idx]
            sh = {s: shuf(s) for s in test}
            per, _ = run(B, test, lambda s: sh[s], True, False); pers.append(per)
        d = []
        for _ in range(300):
            bs = list(rng.choice(test, len(test)))
            d.append(pmap(per_g, bs)[0] - np.mean([pmap(p, bs)[0] for p in pers]))
        d = np.array(d); d = d[~np.isnan(d)]
        ctrl.append({'name': name, 'gate_map': r['test']['map'], 'random_map': float(np.mean([pmap(p, test)[0] for p in pers])),
                     'gate_ap_ped': r['test']['ap_ped'], 'random_ap_ped': float(np.mean([pmap(p, test)[1][1] for p in pers])),
                     'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]})
        print('control', ctrl[-1], flush=True)
    res['random_control'] = ctrl
    os.makedirs(a.out, exist_ok=True)
    res['metric'] = 'lane' if a.lane_metric else 'all'
    json.dump(res, open(os.path.join(a.out, f'risk_gate{"_lane" if a.lane_metric else ""}_fold{a.fold}.json'), 'w'), indent=1)
    print('total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
