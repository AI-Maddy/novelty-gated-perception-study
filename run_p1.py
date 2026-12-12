"""P1 experiment: novelty-gated model-ladder inference on KITTI tracking (tests T1-T5 of
PREREGISTRATION_P1.md). Replays every policy over the cached YOLOv8 n..x detections.

Usage: python run_p1.py KITTI_ROOT CACHE SIGNALS.npz LATENCY.json OUT_DIR [--fold A|B] [--boot 1000]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import Bench, MODELS, CLASSES, flatten, average_precision

LOW, HIGH = ['n', 's'], ['m', 'l', 'x']
R_GRID = [0, .1, .2, .3, .4, .5, .6, .7]
H_GRID = [0, .05, .1, .2, .3, .5, .7, 1.0]
MAX_AGE = 4


# ---------------------------------------------------------------- signals and novelty
class Signals:
    def __init__(self, path):
        z = np.load(path)
        self.thumbs = z['thumbs'].astype(np.float32); self.oxts = z['oxts']; seq = z['seq']
        self.start = {f'{s:04d}': int(np.where(seq == s)[0][0]) for s in np.unique(seq)}

    def feats(self, B, s, t, e, src_m):
        """Features of frame t relative to the last executed frame e (model src_m)."""
        g0 = self.start[s]
        T = float(np.abs(self.thumbs[g0 + t] - self.thumbs[g0 + e]).mean()) if e is not None else 1.0
        vf, vl, wz, af = self.oxts[g0 + t]
        if e is not None:
            b, sc, cl = B.det[s, src_m][e]; sc = sc[sc >= 0.25]
            U = float(np.mean(sc < 0.6)) if len(sc) else 0.0
            K = float(np.sum(sc >= 0.4))
        else:
            U, K = 1.0, 0.0
        return np.array([T, abs(vf), abs(wz), abs(af), U, K, 0.0 if e is None else t - e], np.float32)


FEATS = ['thumb_change', 'speed', 'yaw_rate', 'accel', 'uncertainty', 'objects', 'age']
CONCEPT_W = np.array([0.4, 0.1, 0.1, 0.0, 0.15, 0.0, 0.25])   # a-priori design weights: temporal .4, motion .2, uncertainty .15


def reuse_loss_labels(B, S, seqs):
    """Per frame t>0: X features with e=t-1 (x model) and y=1 if reusing x(t-1) misses >=1 care object
    that fresh x(t) finds (any class)."""
    X, y = [], []
    for s in seqs:
        for t in range(1, B.n[s]):
            X.append(S.feats(B, s, t, t - 1, 'x'))
            lost = 0
            for c in CLASSES:
                fs, ftp, _ = B.matched(s, 'x', t, t, c); rs, rtp, _ = B.matched(s, 'x', t - 1, t, c)
                lost += max(0, int(ftp[fs >= 0.4].sum()) - int(rtp[rs >= 0.4].sum()))
            y.append(lost > 0)
    return np.array(X), np.array(y)


class Scorer:
    def __init__(self, X, y, kind):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6; self.kind = kind
        Z = (X - self.mu) / self.sd
        if kind == 'learned':
            from sklearn.linear_model import LogisticRegression
            self.clf = LogisticRegression(C=1.0, max_iter=2000).fit(Z[:, :6], y)  # age is 1 in training
            self.w, self.b = self.clf.coef_[0], float(self.clf.intercept_[0])
        self.ref = np.sort(self.score(X))

    def score(self, X):
        X = np.atleast_2d(X); Z = (X - self.mu) / self.sd
        if self.kind == 'learned':
            return Z[:, :6] @ self.w + self.b + 0.5 * np.maximum(X[:, 6] - 1, 0)
        return Z @ CONCEPT_W

    def q(self, frac):
        return np.inf if frac >= 1 else (-np.inf if frac <= 0 else float(np.quantile(self.ref, frac)))


def nahi_actions(B, S, sc, s, r, h, low, high):
    tr, th = sc.q(r), sc.q(1 - h)
    acts, e, em = [], None, None
    for t in range(B.n[s]):
        if e is None:
            a = high
        else:
            n = sc.score(S.feats(B, s, t, e, em))[0]
            a = high if n >= th else (None if n < tr else low)
            if a is None and t - e >= MAX_AGE:
                a = low
        acts.append(a)
        if a is not None:
            e, em = t, a
    return acts


def cascade_actions(B, s, high, thr):
    acts = []
    for t in range(B.n[s]):
        b, sc, cl = B.det[s, 'n'][t]; sc = sc[sc >= 0.25]
        U = float(np.mean(sc < 0.6)) if len(sc) else 0.0
        acts.append(('n', high) if U >= thr and t > 0 else ('n',) if t > 0 else ('n', high))
    return acts


def blind_policies():
    P = {}
    for m in MODELS:
        P[f'fixed-{m}'] = lambda n, m=m: [m] * n
        for p in range(2, 7):
            P[f'skip-{m}-{p}'] = lambda n, m=m, p=p: [m if t % p == 0 else None for t in range(n)]
    for hi in HIGH:
        for lo in LOW:
            for p in range(2, 9):
                P[f'interleave-{hi}{lo}-{p}'] = lambda n, hi=hi, lo=lo, p=p: [hi if t % p == 0 else lo for t in range(n)]
    return P


# ---------------------------------------------------------------- evaluation helpers
def run(B, seqs, actfn, gated, cv):
    per, cost = {}, []
    for s in seqs:
        o, c = B.replay(s, actfn(s), gated=gated, cv=cv); per[s] = {k: flatten(v) for k, v in o.items()}; cost.append(c)
    return per, np.concatenate(cost)


def pmap(per, seqs):
    aps = []
    for c in CLASSES:
        sc = np.concatenate([per[s][c][0] for s in seqs]); tp = np.concatenate([per[s][c][1] for s in seqs])
        aps.append(average_precision(sc, tp, sum(per[s][c][2] for s in seqs)))
    return float(np.mean(aps)), aps


def boot_diff(pa, pb, seqs, reps, rng):
    d = []
    for _ in range(reps):
        bs = list(rng.choice(seqs, len(seqs)))
        d.append(pmap(pa, bs)[0] - pmap(pb, bs)[0])
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def auroc(score, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('cache'); ap.add_argument('signals'); ap.add_argument('latency'); ap.add_argument('out')
    ap.add_argument('--fold', default='A'); ap.add_argument('--boot', type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    seqs = [f'{i:04d}' for i in range(21)]
    tune, test = (seqs[:11], seqs[11:]) if a.fold == 'A' else (seqs[11:], seqs[:11])
    lat = json.load(open(a.latency))
    B = Bench(a.root, a.cache, seqs, decode_ms=lat['decode_ms'], gate_ms=lat['gate_ms'])
    B.cv_ms = lat.get('cv_ms', 0.05)
    for s in seqs:          # cost of an executed frame = clean single-thread mean latency of that model
        for m in MODELS:
            B.ms[s, m] = np.full(B.n[s], lat['model_ms'][m])
    S = Signals(a.signals)
    t0 = time.time()

    # novelty scorers fit on the tuning split
    Xtr, ytr = reuse_loss_labels(B, S, tune); Xte, yte = reuse_loss_labels(B, S, test)
    scorers = {k: Scorer(Xtr, ytr, k) for k in ('learned', 'concept')}
    res = {'fold': a.fold, 'tune': tune, 'test': test, 'latency': lat,
           'reuse_loss_rate': {'tune': float(ytr.mean()), 'test': float(yte.mean())},
           'T4_auroc': {k: auroc(v.score(Xte), yte) for k, v in scorers.items()},
           'T4_auroc_single': {f: auroc(Xte[:, i], yte) for i, f in enumerate(FEATS[:6])},
           'learned_coef': dict(zip(FEATS[:6], scorers['learned'].clf.coef_[0].round(3).tolist()))}
    print('T4', res['T4_auroc'], round(time.time() - t0), 's', flush=True)

    # candidate policies, evaluated on both splits
    cands = []
    for name, fn in blind_policies().items():
        for cv in ([False, True] if name.startswith('skip') else [False]):
            cands.append(('blind', name + ('-cv' if cv else ''), (lambda s, fn=fn: fn(B.n[s])), False, cv))
    for hi in ['s', 'm', 'l', 'x']:
        for thr in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
            cands.append(('cascade', f'cascade-{hi}-{thr}', (lambda s, hi=hi, thr=thr: cascade_actions(B, s, hi, thr)), False, False))
    for kind, sc in scorers.items():
        for r in R_GRID:
            for h in H_GRID:
                if r + h > 1: continue
                for lo in LOW:
                    for hi in HIGH:
                        for cv in (False, True):
                            if r == 0 and cv: continue
                            cands.append((f'nahi-{kind}', f'nahi-{kind}-r{r}-h{h}-{lo}{hi}' + ('-cv' if cv else ''),
                                          (lambda s, sc=sc, r=r, h=h, lo=lo, hi=hi: nahi_actions(B, S, sc, s, r, h, lo, hi)), True, cv))
    print(len(cands), 'candidates', flush=True)
    table, store = [], {}
    for fam, name, fn, gated, cv in cands:
        row = {'family': fam, 'name': name}
        for split, ss in (('tune', tune), ('test', test)):
            per, cost = run(B, ss, fn, gated, cv)
            m, aps = pmap(per, ss)
            row[split] = {'map': m, 'ap_car': aps[0], 'ap_ped': aps[1], 'ms': float(cost.mean()),
                          'p99_ms': float(np.percentile(cost, 99))}
            if split == 'test':
                store[name] = per
        table.append(row)
    print('evaluated', round(time.time() - t0), 's', flush=True)

    fx = next(r for r in table if r['name'] == 'fixed-x')
    budget_x = {sp: fx[sp]['ms'] for sp in ('tune', 'test')}
    def best(fams, frac):
        ok = [r for r in table if r['family'] in fams and r['tune']['ms'] <= frac * budget_x['tune']]
        return max(ok, key=lambda r: r['tune']['map']) if ok else None

    # T1
    t1 = best(['nahi-learned'], 0.40)
    res['T1'] = {'config': t1['name'], 'test_cost_frac': t1['test']['ms'] / budget_x['test'],
                 'test_retention': t1['test']['map'] / fx['test']['map'],
                 'pass': bool(t1['test']['map'] / fx['test']['map'] >= 0.98)}
    # T2
    t2 = []
    for frac in (0.25, 0.40, 0.60):
        n_, b_ = best(['nahi-learned'], frac), best(['blind'], frac)
        lo, hi = boot_diff(store[n_['name']], store[b_['name']], test, a.boot, rng)
        t2.append({'budget': frac, 'nahi': n_['name'], 'blind': b_['name'],
                   'nahi_map': n_['test']['map'], 'blind_map': b_['test']['map'],
                   'nahi_cost_frac': n_['test']['ms'] / budget_x['test'], 'blind_cost_frac': b_['test']['ms'] / budget_x['test'],
                   'diff': n_['test']['map'] - b_['test']['map'], 'ci95': [lo, hi], 'win': lo > 0})
    res['T2'] = {'budgets': t2, 'pass': sum(x['win'] for x in t2) >= 2}
    # T3: random-tier control at the T1 configuration
    cfg = next(c for c in cands if c[1] == t1['name'])
    acts = {s: cfg[2](s) for s in test}
    rand_pers = []
    for seed in range(20):
        r2 = np.random.default_rng(100 + seed)
        def shuf(s):
            x = acts[s][1:]; idx = r2.permutation(len(x)); return [acts[s][0]] + [x[i] for i in idx]
        sh = {s: shuf(s) for s in test}
        per, _ = run(B, test, lambda s: sh[s], True, cfg[4]); rand_pers.append(per)
    def pooled_rand(bs):
        return np.mean([pmap(p, bs)[0] for p in rand_pers])
    d = []
    for _ in range(max(200, a.boot // 5)):
        bs = list(rng.choice(test, len(test)))
        d.append(pmap(store[t1['name']], bs)[0] - pooled_rand(bs))
    res['T3'] = {'nahi_map': t1['test']['map'], 'random_map_mean': float(pooled_rand(test)),
                 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    res['T3']['pass'] = res['T3']['ci95'][0] > 0
    # T5: tail latency at the T1 configuration
    res['T5'] = {'nahi_p99': t1['test']['p99_ms'], 'fixed_x_p99': fx['test']['p99_ms'],
                 'reduction': 1 - t1['test']['p99_ms'] / fx['test']['p99_ms']}
    res['T5']['pass'] = res['T5']['reduction'] >= 0.30
    # ablation: concept weights vs learned, cv on/off, at the same budgets
    res['ablation'] = {}
    for frac in (0.25, 0.40, 0.60):
        res['ablation'][str(frac)] = {f: (lambda r: r and {'name': r['name'], 'test_map': r['test']['map'],
                                                            'cost_frac': r['test']['ms'] / budget_x['test']})(best([f], frac))
                                      for f in ('nahi-learned', 'nahi-concept', 'blind', 'cascade')}
    res['table'] = table
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f'p1_fold{a.fold}.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('T1', 'T2', 'T3', 'T4_auroc', 'T5')}, indent=1))
    print('total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
