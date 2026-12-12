"""Figures for P1 from results/p1_foldA.json (+ fold B if present).
Usage: python figs_p1.py RESULTS_DIR FIG_DIR"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COL = {'blind': '#4c78a8', 'cascade': '#f58518', 'nahi-learned': '#54a24b', 'nahi-concept': '#b279a2'}
LAB = {'blind': 'content-blind (fixed / skip / interleave)', 'cascade': 'confidence cascade',
       'nahi-learned': 'NAHI gate (learned score)', 'nahi-concept': 'NAHI gate (proposal weights)'}


def frontier(pts):
    pts = sorted(pts); out, best = [], -1
    for c, m in pts:
        if m > best:
            out.append((c, m)); best = m
    return np.array(out)


def main(rdir, fdir):
    os.makedirs(fdir, exist_ok=True)
    for fold in ('A', 'B'):
        p = os.path.join(rdir, f'p1_fold{fold}.json')
        if not os.path.exists(p):
            continue
        R = json.load(open(p)); T = R['table']
        fx = next(r for r in T if r['name'] == 'fixed-x')['test']
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for fam in COL:
            pts = [(r['test']['ms'] / fx['ms'], r['test']['map'] / fx['map']) for r in T if r['family'] == fam]
            if not pts:
                continue
            P = np.array(pts); ax.scatter(P[:, 0], P[:, 1], s=3, alpha=.25, color=COL[fam])
            F = frontier(pts); ax.plot(F[:, 0], F[:, 1], color=COL[fam], lw=1.4, label=LAB[fam])
        for r in T:
            if r['name'].startswith('fixed-'):
                ax.annotate(r['name'][-1], (r['test']['ms'] / fx['ms'], r['test']['map'] / fx['map']), fontsize=7)
        ax.axhline(0.98, ls=':', c='k', lw=.8); ax.axvline(0.40, ls=':', c='k', lw=.8)
        ax.set_xlabel('mean CPU latency / always-x'); ax.set_ylabel('mAP / always-x')
        ax.set_xlim(0, 1.05); ax.set_ylim(0.4, 1.05); ax.legend(fontsize=6, loc='lower right'); fig.tight_layout()
        fig.savefig(os.path.join(fdir, f'pareto_fold{fold}.pdf')); plt.close(fig)
    print('figures in', fdir)


if __name__ == '__main__':
    main(*sys.argv[1:3])
