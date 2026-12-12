"""Person-triggered escalation gate (exploratory; suggested after the pre-registered tests).

On a moving vehicle every frame is new, so the small detector runs locally on every frame.
The larger model is run only when the small model sees a person, optionally only a person in
the vehicle's path; otherwise the small model's output is used. Rationale: a pedestrian in front
of the car is the case worth the extra compute, anything else is more road.

Variants: small in {n, s}; large in {m, l, x}; person score threshold tau in {0.25, 0.4, 0.6};
region in {any (whole frame), path (box centre in the central half of the image width and box
bottom in the lower 40 % of the image), near (path and box height >= 50 px)}.

Compared, on the test split, with (1) content-blind schedules chosen the same way as test T2 at
budgets of 25 / 40 / 60 % of always-x, with a sequence bootstrap; and (2) a random-escalation
control that escalates the same share of frames chosen at random (20 seeds). Pedestrian AP and
recall of in-path pedestrians are reported separately, since they are what the gate protects.

Usage: python run_person_gate.py KITTI_ROOT CACHE LATENCY.json P1_RESULT.json OUT_DIR --fold A|B
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_eval import Bench, MODELS, CLASSES, IOU, iou_matrix
from run_p1 import run, pmap, boot_diff, blind_policies

W, H = 1242.0, 375.0     # KITTI image size (sequences differ by a few pixels)
BUDGETS = (0.25, 0.40, 0.60)


def in_region(b, region):
    if region == 'any' or len(b) == 0:
        return np.ones(len(b), bool)
    cx = (b[:, 0] + b[:, 2]) / 2; ok = (cx > W / 4) & (cx < 3 * W / 4) & (b[:, 3] > 0.6 * H)
    if region == 'near':
        ok &= (b[:, 3] - b[:, 1]) >= 50
    return ok


def person_actions(B, s, small, large, tau, region):
    acts = []
    for t in range(B.n[s]):
        b, sc, cl = B.det[s, small][t]
        k = (cl == 0) & (sc >= tau)
        acts.append((small, large) if in_region(b[k], region).any() else small)
    return acts


def path_ped_recall(B, s, acts):
    """Recall at score >= 0.4 of 'care' pedestrians whose box is in the path region."""
    hit = tot = 0
    for t, a in enumerate(acts):
        m = a[-1] if isinstance(a, tuple) else a
        g = B.gt[s]['Pedestrian'][t][0]; g = g[in_region(g, 'path')]
        if not len(g): continue
        b, sc, cl = B.det[s, m][t]; d = b[(cl == 0) & (sc >= 0.4)]
        tot += len(g)
        if len(d): hit += int((iou_matrix(g, d)[0].max(1) >= IOU).sum())
    return hit, tot


def main():
    ap = argparse.ArgumentParser()
    for x in ('root', 'cache', 'latency', 'p1', 'out'): ap.add_argument(x)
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
    p1 = json.load(open(a.p1)); table = {r['name']: r for r in p1['table']}
    xc = {sp: table['fixed-x'][sp]['ms'] for sp in ('tune', 'test')}
    blind = blind_policies(); t0 = time.time()

    def blind_acts(name):
        cv = name.endswith('-cv'); fn = blind[name[:-3] if cv else name]
        return (lambda s: fn(B.n[s])), cv

    rows, store = [], {}
    for small in ('n', 's'):
        for large in ('m', 'l', 'x'):
            for tau in (0.25, 0.4, 0.6):
                for region in ('any', 'path', 'near'):
                    name = f'person-{small}{large}-{tau}-{region}'
                    r = {'name': name, 'small': small, 'large': large, 'tau': tau, 'region': region}
                    for sp, ss in (('tune', tune), ('test', test)):
                        acts = {s: person_actions(B, s, small, large, tau, region) for s in ss}
                        per, cost = run(B, ss, lambda s: acts[s], False, False)
                        m, aps = pmap(per, ss)
                        h = [path_ped_recall(B, s, acts[s]) for s in ss]
                        r[sp] = {'map': m, 'ap_car': aps[0], 'ap_ped': aps[1], 'ms': float(cost.mean()),
                                 'cost_frac': float(cost.mean()) / xc[sp], 'p99_ms': float(np.percentile(cost, 99)),
                                 'escalated': float(np.mean([isinstance(x, tuple) for s in ss for x in acts[s]])),
                                 'path_ped_recall': sum(x[0] for x in h) / max(1, sum(x[1] for x in h))}
                        if sp == 'test': store[name] = (per, acts)
                    rows.append(r)
    print('evaluated', len(rows), round(time.time() - t0), 's', flush=True)
    # references: fixed models' path-pedestrian recall
    ref = {}
    for m in MODELS:
        acts = {s: [m] * B.n[s] for s in test}
        h = [path_ped_recall(B, s, acts[s]) for s in test]
        ref[m] = {'map': table[f'fixed-{m}']['test']['map'], 'ap_ped': table[f'fixed-{m}']['test']['ap_ped'],
                  'cost_frac': table[f'fixed-{m}']['test']['ms'] / xc['test'],
                  'path_ped_recall': sum(x[0] for x in h) / max(1, sum(x[1] for x in h))}
    res = {'fold': a.fold, 'tune': tune, 'test': test, 'fixed': ref, 'rows': rows}

    # T2-style comparison at the three budgets
    comp = []
    for frac in BUDGETS:
        ok = [r for r in rows if r['tune']['ms'] <= frac * xc['tune']]
        if not ok:
            comp.append({'budget': frac, 'person': None}); continue
        rp = max(ok, key=lambda r: r['tune']['map'])
        bb = max([t for t in table.values() if t['family'] == 'blind' and t['tune']['ms'] <= frac * xc['tune']],
                 key=lambda r: r['tune']['map'])
        fn, cv = blind_acts(bb['name']); per_b, _ = run(B, test, fn, False, cv)
        lo, hi = boot_diff(store[rp['name']][0], per_b, test, a.boot, rng)
        comp.append({'budget': frac, 'person': {k: rp[k] for k in ('name',)} | {'test': rp['test']},
                     'blind': {'name': bb['name'], 'map': bb['test']['map'], 'ap_ped': bb['test']['ap_ped'],
                               'cost_frac': bb['test']['ms'] / xc['test']},
                     'diff': rp['test']['map'] - bb['test']['map'], 'ci95': [lo, hi], 'win': lo > 0})
        print('budget', frac, rp['name'], round(comp[-1]['diff'], 4), [round(lo, 4), round(hi, 4)], flush=True)
    res['budget'] = comp

    # random-escalation control for every selected configuration and the s->m 'path' gates
    ctrl = []
    names = {c['person']['name'] for c in comp if c['person']} | {f'person-{sm}m-0.4-{rg}' for sm in 'ns' for rg in ('any', 'path')}
    for name in sorted(names):
        per_g, acts = store[name]; r = next(x for x in rows if x['name'] == name)
        pers = []
        for seed in range(20):
            r2 = np.random.default_rng(1000 + seed)
            sh = {s: [acts[s][i] for i in r2.permutation(len(acts[s]))] for s in test}
            per, _ = run(B, test, lambda s: sh[s], False, False); pers.append(per)
        d = []
        for _ in range(300):
            bs = list(rng.choice(test, len(test)))
            d.append(pmap(per_g, bs)[0] - np.mean([pmap(p, bs)[0] for p in pers]))
        rnd_ped = np.mean([pmap(p, test)[1][1] for p in pers])
        ctrl.append({'name': name, 'gate_map': r['test']['map'], 'random_map': float(np.mean([pmap(p, test)[0] for p in pers])),
                     'gate_ap_ped': r['test']['ap_ped'], 'random_ap_ped': float(rnd_ped),
                     'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], 'escalated': r['test']['escalated']})
        print('control', ctrl[-1], flush=True)
    res['random_control'] = ctrl
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f'person_gate_fold{a.fold}.json'), 'w'), indent=1)
    print('total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
