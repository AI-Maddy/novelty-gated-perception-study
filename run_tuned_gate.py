"""Post-hoc tuning of the semantic / risk-tiered gate (exploratory, explicitly post hoc).

Searches a large space of gate conditions on one half of KITTI tracking and reports the
selected gate on the other half (both directions), plus the in-sample optimum (selected on
the evaluation half itself, an upper bound that overstates what tuning can deliver).

Search space (random sample of N_CFG configurations plus the hand-designed gates):
  small model n/s; escalation model(s); person/cyclist score threshold; which classes trigger
  (person, person+cyclist, person+cyclist+near vehicle in ego lane); ego-lane corridor width
  scale and horizon; adjacent-lane multiplier; minimum ego speed for "moving"; minimum box
  height; edge-density skip gate (off or a low percentile) with maximum reuse age.
Objective on the tuning half: in-lane mAP minus the best content-blind schedule whose cost on
that half is no higher (both scored with the in-lane metric of run_risk_gate.py --lane-metric).
Held-out report: same margin on the other half (blind schedule chosen on that half's data,
which favours the blind side), a sequence-bootstrap CI against the blind schedule chosen on the
tuning half at the gate's tuning cost (as in T2), and the random-escalation control.

Usage: python run_tuned_gate.py KITTI_ROOT CACHE SIGNALS.npz REDUCTO_FRAMES.npz LATENCY.json OUT_DIR [--n 400]
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import Bench, MODELS, iou_matrix
from run_p1 import run, pmap, boot_diff, blind_policies
import run_risk_gate as RG

W, H = RG.W, RG.H


def lane_of(x, y, cfg):
    x, y = np.asarray(x, float), np.asarray(y, float)
    f = (y - cfg['hor'] * H) / ((1 - cfg['hor']) * H)
    half = cfg['width'] * (0.03 + 0.17 * np.clip(f, 0, None)) * W
    d = np.abs(x - W / 2)
    out = np.where(d <= half, 0, np.where(d <= cfg['adj'] * half, 1, 2))
    return np.where(f < 0, 2, out)


def grade(b, sc, cl, speed, cfg):
    if len(b) == 0: return 0
    keep = (b[:, 3] - b[:, 1]) >= cfg['min_h']
    b, sc, cl = b[keep], sc[keep], cl[keep]
    if len(b) == 0: return 0
    lanes = lane_of((b[:, 0] + b[:, 2]) / 2, b[:, 3], cfg)
    person = (cl == 0) & (sc >= cfg['tau']); bike = (cl == 1) & (sc >= cfg['tau'])
    vru = person.copy()
    if cfg['trigger'] != 'person':
        vru |= bike
    moving = speed >= cfg['v_min']
    if not moving: return 0
    if (vru & (lanes == 0)).any(): return 2
    if cfg['trigger'] == 'vru+vehicle':
        veh = np.isin(cl, (2, 5, 7)) & (sc >= 0.4) & (lanes == 0) & ((b[:, 3] - b[:, 1]) >= 80)
        if veh.any(): return 1
    if cfg['adj_escalate'] and (vru & (lanes == 1)).any(): return 1
    return 0


def actions(B, s, g0, edge, speed, cfg):
    acts, age = [], 0
    for t in range(B.n[s]):
        if cfg['edge_thr'] > 0 and t > 0 and edge[g0 + t] < cfg['edge_thr'] and age < cfg['max_age']:
            acts.append(None); age += 1; continue
        age = 0
        b, sc, cl = B.det[s, cfg['small']][t]
        r = grade(b, sc, cl, abs(speed[g0 + t]), cfg)
        acts.append(cfg['small'] if r == 0 else (cfg['small'], cfg['mid'] if r == 1 else cfg['large']))
    return acts


def sample_cfgs(n, edge_q, rng):
    out = []
    pairs = [(s, m, l) for s in 'ns' for m, l in (('s', 'm'), ('m', 'm'), ('m', 'l'), ('m', 'x'), ('l', 'l'), ('l', 'x'))
             if MODELS.index(m) > MODELS.index(s)]
    while len(out) < n:
        s, m, l = pairs[rng.integers(len(pairs))]
        eq = ['off', 2, 5, 10][rng.integers(4)]
        out.append({'small': s, 'mid': m, 'large': l,
                    'tau': float(rng.choice([0.2, 0.25, 0.3, 0.4, 0.5])),
                    'trigger': str(rng.choice(['person', 'vru', 'vru+vehicle'])),
                    'width': float(rng.choice([0.6, 0.8, 1.0, 1.25, 1.5, 2.0])),
                    'hor': float(rng.choice([0.42, 0.47, 0.52])), 'adj': float(rng.choice([2.0, 3.0, 4.0])),
                    'adj_escalate': bool(rng.integers(2)), 'v_min': float(rng.choice([0.0, 1.0, 3.0])),
                    'min_h': float(rng.choice([0, 25, 40])),
                    'edge_q': eq, 'edge_thr': -1.0 if eq == 'off' else float(edge_q[eq]), 'max_age': int(rng.choice([1, 2]))})
    # the hand-designed gates of the paper as reference points
    for s, m, l in (('n', 's', 'm'), ('s', 'm', 'm'), ('s', 'm', 'l')):
        out.append({'small': s, 'mid': m, 'large': l, 'tau': 0.25, 'trigger': 'vru', 'width': 1.0, 'hor': 0.47, 'adj': 3.0,
                    'adj_escalate': True, 'v_min': 1.0, 'min_h': 0.0, 'edge_q': 'off', 'edge_thr': -1.0, 'max_age': 1, 'hand': True})
    return out


def main():
    ap = argparse.ArgumentParser()
    for x in ('root', 'cache', 'signals', 'frames', 'latency', 'out'): ap.add_argument(x)
    ap.add_argument('--n', type=int, default=400); ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    seqs = [f'{i:04d}' for i in range(21)]; halves = {'H1': seqs[:11], 'H2': seqs[11:]}
    lat = json.load(open(a.latency))
    z = np.load(a.frames); fr = z['frames']; seq_of = z['seq']
    start = {f'{s:04d}': int(np.where(seq_of == s)[0][0]) for s in np.unique(seq_of)}
    cv2.setNumThreads(1); m = RG.ego_mask(fr.shape[1:]); edge = np.zeros(len(fr), np.float32); ms = []
    for i, g in enumerate(fr):
        t = time.perf_counter(); e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 101, 255)
        edge[i] = float((e[m] > 0).mean()); ms.append(1000 * (time.perf_counter() - t))
    speed = np.load(a.signals)['oxts'][:, 0]
    B = Bench(a.root, a.cache, seqs, decode_ms=lat['decode_ms'], gate_ms=float(np.mean(ms)))
    for s in seqs:
        for mm in MODELS:
            B.ms[s, mm] = np.full(B.n[s], lat['model_ms'][mm])
    # in-lane metric with the paper's fixed corridor (the metric is not tuned)
    for s in seqs:
        for c, per_f in B.gt[s].items():
            for g in per_f:
                off = (RG.lane_of((g[0][:, 0] + g[0][:, 2]) / 2, g[0][:, 3]) == 2) if len(g[0]) else np.zeros(0, bool)
                g[1] = np.vstack([g[1], g[0][off]]); g[2] = np.append(g[2], np.zeros(off.sum(), bool)); g[0] = g[0][~off]
    t0 = time.time(); blind = blind_policies()
    bl = {h: {} for h in halves}; blind_per = {h: {} for h in halves}
    for name, fn in blind.items():
        for cv in ([False, True] if name.startswith('skip') else [False]):
            nm = name + ('-cv' if cv else '')
            for h, ss in halves.items():
                per, cost = run(B, ss, lambda s, fn=fn: fn(B.n[s]), False, cv)
                bl[h][nm] = {'map': pmap(per, ss)[0], 'ap_ped': pmap(per, ss)[1][1], 'ms': float(cost.mean())}
                blind_per[h][nm] = per
    xc = {h: bl[h]['fixed-x']['ms'] for h in halves}
    print('blind done', round(time.time() - t0), 's', flush=True)
    edge_q = {q: float(np.quantile(edge, q / 100)) for q in (2, 5, 10)}   # thresholds from all frames' edge density (no labels used)
    cfgs = sample_cfgs(a.n, edge_q, rng)
    rows, pers = [], {}
    for i, cfg in enumerate(cfgs):
        r = {'cfg': cfg}
        for h, ss in halves.items():
            acts = {s: actions(B, s, start[s], edge, speed, cfg) for s in ss}
            per, cost = run(B, ss, lambda s: acts[s], True, False)
            mp, aps = pmap(per, ss); c = float(cost.mean())
            ok = [v for v in bl[h].values() if v['ms'] <= c * 1.0001]
            fm = max(v['map'] for v in ok) if ok else np.nan
            al = [x for s in ss for x in acts[s]]
            r[h] = {'map': mp, 'ap_ped': aps[1], 'ms': c, 'cost_frac': c / xc[h], 'frontier_map': fm, 'margin': mp - fm,
                    'skipped': float(np.mean([x is None for x in al])), 'escalated': float(np.mean([isinstance(x, tuple) for x in al]))}
            pers[i, h] = (per, acts)
        rows.append(r)
        if i % 50 == 0: print(i, round(time.time() - t0), 's', flush=True)
    res = {'n_cfg': len(cfgs), 'edge_q': edge_q, 'rows': rows, 'directions': []}
    for tune_h, test_h in (('H1', 'H2'), ('H2', 'H1')):
        ss = halves[test_h]
        valid = [i for i, r in enumerate(rows) if not np.isnan(r[tune_h]['margin'])]
        sel = max(valid, key=lambda i: rows[i][tune_h]['margin'])
        ins = max([i for i, r in enumerate(rows) if not np.isnan(r[test_h]['margin'])], key=lambda i: rows[i][test_h]['margin'])
        # pre-specified blind comparator: best on the tuning half at no greater tuning cost
        okb = [(k, v) for k, v in bl[tune_h].items() if v['ms'] <= rows[sel][tune_h]['ms'] * 1.0001]
        bname = max(okb, key=lambda kv: kv[1]['map'])[0]
        lo, hi = boot_diff(pers[sel, test_h][0], blind_per[test_h][bname], ss, a.boot, rng)
        per_g, acts = pers[sel, test_h]; rp = []
        for seed in range(20):
            r2 = np.random.default_rng(3000 + seed)
            def shuf(s):
                x = acts[s][1:]; idx = r2.permutation(len(x)); return [acts[s][0]] + [x[j] for j in idx]
            sh = {s: shuf(s) for s in ss}
            p, _ = run(B, ss, lambda s: sh[s], True, False); rp.append(p)
        d = []
        for _ in range(300):
            bs = list(rng.choice(ss, len(ss)))
            d.append(pmap(per_g, bs)[0] - np.mean([pmap(p, bs)[0] for p in rp]))
        d = np.array(d); d = d[~np.isnan(d)]
        rank = sorted(valid, key=lambda i: -rows[i][test_h]['margin']).index(sel) + 1
        res['directions'].append({
            'tune': tune_h, 'test': test_h, 'selected': rows[sel]['cfg'], 'tune_result': rows[sel][tune_h], 'test_result': rows[sel][test_h],
            'test_rank_of_selected': rank, 'blind_prespecified': {'name': bname, 'test_map': bl[test_h][bname]['map'], 'test_cost_frac': bl[test_h][bname]['ms'] / xc[test_h]},
            'diff_vs_prespecified_blind': rows[sel][test_h]['map'] - bl[test_h][bname]['map'], 'ci95': [lo, hi],
            'random_control': {'random_map': float(np.mean([pmap(p, ss)[0] for p in rp])), 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]},
            'in_sample_best': {'cfg': rows[ins]['cfg'], 'result': rows[ins][test_h]},
            'share_cfgs_above_frontier_test': float(np.mean([rows[i][test_h]['margin'] > 0 for i in valid]))})
        print(json.dumps(res['directions'][-1], indent=1, default=float), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, 'tuned_gate.json'), 'w'), indent=1, default=float)
    print('total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
