"""P2: agreement-gated camera-LiDAR late fusion on KITTI tracking (tests F1-F4 of
PREREGISTRATION_P2.md).
Usage: python run_p2.py KITTI_ROOT CACHE OUT_DIR [--model s] [--fold A|B] [--boot 1000]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import CLASSES, load_gt, iou_matrix, IOU, MIN_H, average_precision
from sklearn.linear_model import LogisticRegression

RATES = [0.1, 0.2, 0.3, 0.5]


def label_dets(boxes, scores, gt_c):
    """Per detection (original order): 1 TP, 0 FP, -1 ignored/too small (greedy by score)."""
    care, ign, dc = gt_c
    lab = np.full(len(boxes), -1, np.int8)
    big = (boxes[:, 3] - boxes[:, 1]) >= MIN_H
    order = [i for i in np.argsort(-scores) if big[i]]
    used = np.zeros(len(care), bool)
    ic = iou_matrix(boxes, care)[0] if len(care) and len(boxes) else np.zeros((len(boxes), 0))
    if len(ign) and len(boxes):
        iu, ia = iou_matrix(boxes, ign); hit = (((iu >= IOU) & ~dc[None]) | ((ia >= IOU) & dc[None])).any(1)
    else:
        hit = np.zeros(len(boxes), bool)
    for i in order:
        if ic.shape[1]:
            c = np.where(~used, ic[i], -1); j = int(np.argmax(c))
            if c[j] >= IOU:
                used[j] = True; lab[i] = 1; continue
        lab[i] = -1 if hit[i] else 0
    return lab


def load(root, cache, model, seqs):
    D = {}
    for s in seqs:
        z = np.load(os.path.join(cache, model, f'{s}.npz')); L = np.load(os.path.join(cache, f'lidar_{model}', f'{s}.npz'))
        F = int(z['nframes']); gt = load_gt(root, s, F)
        fr, cl, sc, bx = z['frame'], z['classes'], z['scores'], z['boxes']
        lab = np.full(len(sc), -2, np.int8); ngt = {c: 0 for c in CLASSES}
        for f in range(F):
            for c, cid in CLASSES.items():
                k = np.where((fr == f) & (cl == cid))[0]
                lab[k] = label_dets(bx[k], sc[k], gt[c][f]); ngt[c] += len(gt[c][f][0])
        D[s] = dict(fr=fr, cl=cl, sc=sc, lab=lab, ngt=ngt, F=F, feats=L['feats'], has=L['has_scan'],
                    fuse_ms=L['fuse_ms'], gate_ms=L['gate_ms'], occ=L['occ_cue'])
    return D


def X_of(d):
    f = d['feats']; sc = np.clip(d['sc'], 1e-4, 1 - 1e-4)
    return np.c_[np.log(sc / (1 - sc)), np.log1p(f[:, 0]), np.log1p(f[:, 0] / np.maximum(f[:, 4], 1e-3)),
                 f[:, 3], np.log1p(f[:, 2]), np.log1p(f[:, 1]), d['has'].astype(float), (d['cl'] == 0).astype(float)]


def fit(D, seqs):
    X = np.concatenate([X_of(D[s]) for s in seqs]); y = np.concatenate([D[s]['lab'] for s in seqs])
    k = y >= 0
    fused = LogisticRegression(C=1.0, max_iter=3000).fit(X[k], y[k])
    cam = LogisticRegression(C=1.0, max_iter=3000).fit(X[k][:, [0, 7]], y[k])
    return fused, cam


def pmap(D, seqs, conf):
    aps = []
    for c, cid in CLASSES.items():
        sc, tp, ng = [], [], 0
        for s in seqs:
            d = D[s]; k = (d['cl'] == cid) & (d['lab'] >= 0)
            sc.append(conf[s][k]); tp.append(d['lab'][k] == 1); ng += d['ngt'][c]
        aps.append(average_precision(np.concatenate(sc), np.concatenate(tp), ng))
    return float(np.mean(aps)), aps


def confs(D, seqs, fused, cam, fuse_frames):
    """fuse_frames[s]: bool per frame; fused probability where fused, calibrated camera probability elsewhere."""
    out = {}
    for s in seqs:
        d = D[s]; X = X_of(d)
        pc = cam.predict_proba(X[:, [0, 7]])[:, 1]; pf = fused.predict_proba(X)[:, 1]
        out[s] = np.where(fuse_frames[s][d['fr']], pf, pc)
    return out


def cues(D, s, reg):
    d = D[s]; F = d['F']
    amb = np.zeros(F); cnt = np.zeros(F)
    for f in range(F):
        k = d['fr'] == f; v = d['sc'][k]
        v25 = v[v >= 0.25]; amb[f] = np.mean(v25 < 0.6) if len(v25) else 0.0; cnt[f] = np.sum(v >= 0.4)
    pred = reg[0] + reg[1] * cnt
    dis = np.abs(np.log1p(d['occ']) - pred) * (d['occ'] > 0)
    return {'camera_ambiguity': amb, 'lidar_camera_disagreement': dis, 'combined': amb / 0.3 + dis / 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('cache'); ap.add_argument('out')
    ap.add_argument('--model', default='s'); ap.add_argument('--fold', default='A'); ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args(); rng = np.random.default_rng(0)
    seqs = [f'{i:04d}' for i in range(21)]
    tune, test = (seqs[:11], seqs[11:]) if a.fold == 'A' else (seqs[11:], seqs[:11])
    D = load(a.root, a.cache, a.model, seqs)
    fused, cam = fit(D, tune)
    allF = {s: np.ones(D[s]['F'], bool) for s in seqs}; noF = {s: np.zeros(D[s]['F'], bool) for s in seqs}
    c_cam, c_all = confs(D, test, fused, cam, noF), confs(D, test, fused, cam, allF)
    m_cam, ap_cam = pmap(D, test, c_cam); m_all, ap_all = pmap(D, test, c_all)
    raw = {s: D[s]['sc'] for s in test}; m_raw, _ = pmap(D, test, raw)

    def boot(ca, cb, reps=a.boot):
        d = []
        for _ in range(reps):
            bs = list(rng.choice(test, len(test))); d.append(pmap(D, bs, ca)[0] - pmap(D, bs, cb)[0])
        return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    res = {'model': a.model, 'fold': a.fold, 'camera_raw_map': m_raw, 'camera_map': m_cam, 'camera_aps': ap_cam,
           'fusion_map': m_all, 'fusion_aps': ap_all, 'coef': fused.coef_[0].round(3).tolist()}
    res['F1'] = {'gain': m_all - m_cam, 'ci95': boot(c_all, c_cam)}; res['F1']['pass'] = res['F1']['ci95'][0] > 0
    # gate cues: occupancy ~ camera count regression on tune frames
    cnt, occ = [], []
    for s in tune:
        d = D[s]
        for f in range(d['F']):
            if d['occ'][f] > 0:
                cnt.append(np.sum(d['sc'][d['fr'] == f] >= 0.4)); occ.append(np.log1p(d['occ'][f]))
    reg = np.polyfit(cnt, occ, 1)[::-1]
    CT = {s: cues(D, s, reg) for s in seqs}
    gain = m_all - m_cam; rows = []
    fuse_cost_all = float(np.mean(np.concatenate([D[s]['fuse_ms'] for s in test])))
    for cue in ('camera_ambiguity', 'lidar_camera_disagreement', 'combined'):
        ref = np.concatenate([CT[s][cue] for s in tune])
        for r in RATES:
            th = np.quantile(ref, 1 - r)
            ff = {s: CT[s][cue] >= th for s in test}
            cg = confs(D, test, fused, cam, ff); mg, _ = pmap(D, test, cg)
            rate = float(np.mean(np.concatenate(list(ff.values()))))
            cost = float(np.mean(np.concatenate([D[s]['gate_ms'] + D[s]['fuse_ms'] * ff[s] for s in test])))
            rand = []
            for seed in range(20):
                rr = np.random.default_rng(seed)
                fr_ = {s: rr.random(D[s]['F']) < rate for s in test}
                rand.append(confs(D, test, fused, cam, fr_))
            def rmap(bs): return np.mean([pmap(D, bs, cr)[0] for cr in rand])
            d = []
            for _ in range(max(200, a.boot // 5)):
                bs = list(rng.choice(test, len(test))); d.append(pmap(D, bs, cg)[0] - rmap(bs))
            rows.append({'cue': cue, 'target_rate': r, 'rate': rate, 'map': mg, 'gain_kept': (mg - m_cam) / gain if gain else None,
                         'random_map': float(rmap(test)), 'vs_random_ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                         'cost_ms': cost, 'cost_frac_of_always': cost / fuse_cost_all})
            print(rows[-1], flush=True)
    res['gated'] = rows; res['fusion_ms_always'] = fuse_cost_all
    r30 = [x for x in rows if x['target_rate'] == 0.3]
    res['F2'] = {x['cue']: {'rate': x['rate'], 'gain_kept': x['gain_kept'] if gain > 0 else None,
                            'pass': bool(gain > 0 and x['rate'] <= 0.33 and (x['gain_kept'] or 0) >= 0.9)} for x in r30}
    res['F3'] = {x['cue']: {'ci95': x['vs_random_ci95'], 'pass': x['vs_random_ci95'][0] > 0} for x in r30}
    res['F4'] = {x['cue']: {'cost_frac': x['cost_frac_of_always'], 'pass': x['cost_frac_of_always'] <= 0.4} for x in r30}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f'p2_{a.model}_fold{a.fold}.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('camera_map', 'fusion_map', 'F1', 'F2', 'F3', 'F4')}, indent=1))


if __name__ == '__main__':
    main()
