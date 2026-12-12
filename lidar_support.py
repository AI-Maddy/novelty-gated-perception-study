"""P2: per-detection LiDAR support features for camera boxes on KITTI tracking, plus the
measured CPU cost of the fusion path and of the cheap agreement cue.

For model M (cache/<M>/<seq>.npz) writes cache/lidar_<M>/<seq>.npz with, aligned to the
cached detections: npts, depth_med, depth_iqr, near_frac (share of in-box points within
+-1.5 m of the nearest dense depth mode), exp_pts (expected count for a box at that range,
from box area * range^-2 scaling), has_scan; and per frame: fuse_ms, gate_ms, occ_cue.
Usage: python lidar_support.py KITTI_ROOT CACHE MODEL
"""
import os, sys, time
import numpy as np


def calib(path):
    d = {}
    for line in open(path):
        k, *v = line.replace(':', ' ').split()
        d[k] = np.array([float(x) for x in v])
    P2 = d['P2'].reshape(3, 4)
    R = np.eye(4); R[:3, :3] = d['R_rect'].reshape(3, 3)
    T = np.eye(4); T[:3, :4] = d['Tr_velo_cam'].reshape(3, 4)
    return P2 @ R @ T


def project(pts, M):
    p = pts[pts[:, 0] > 1.0]
    h = np.c_[p[:, :3], np.ones(len(p))] @ M.T
    z = h[:, 2]; u = h[:, 0] / z; v = h[:, 1] / z
    k = (u >= 0) & (u < 1242) & (v >= 0) & (v < 375)
    return u[k], v[k], z[k], p[k]


def box_feats(u, v, z, boxes):
    F = np.zeros((len(boxes), 5), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        m = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
        zz = np.sort(z[m]); n = len(zz)
        if n == 0:
            F[i] = [0, 0, 0, 0, 0]; continue
        # nearest dense depth mode: start of the densest 3 m window among the nearest 60% of points
        lo = zz[: max(1, int(0.6 * n))]
        j = np.searchsorted(zz, lo + 3.0) - np.arange(len(lo))
        mode = lo[int(np.argmax(j))] + 1.5
        near = np.mean(np.abs(zz - mode) <= 1.5)
        F[i] = [n, mode, np.subtract(*np.percentile(zz, [75, 25])), near, 0.0]  # col 4 filled in main()
    return F


def main(root, cache, model):
    out_dir = os.path.join(cache, f'lidar_{model}'); os.makedirs(out_dir, exist_ok=True)
    for s in sorted(os.listdir(os.path.join(root, 'training/velodyne'))):
        out = os.path.join(out_dir, f'{s}.npz')
        if os.path.exists(out):
            continue
        M = calib(os.path.join(root, 'training/calib', f'{s}.txt'))
        z = np.load(os.path.join(cache, model, f'{s}.npz'))
        boxes, fr, F = z['boxes'], z['frame'], int(z['nframes'])
        feats = np.zeros((len(boxes), 5), np.float32); has = np.zeros(len(boxes), bool)
        fuse_ms, gate_ms, occ = np.zeros(F, np.float32), np.zeros(F, np.float32), np.zeros(F, np.float32)
        for f in range(F):
            p = os.path.join(root, 'training/velodyne', s, f'{f:06d}.bin')
            if not os.path.exists(p):
                continue
            pts = np.fromfile(p, np.float32).reshape(-1, 4)
            t = time.perf_counter()   # cheap cue: 1/16 subsample, forward non-ground occupancy
            sub = pts[::16]; fwd = sub[(sub[:, 0] > 2) & (sub[:, 0] < 40) & (np.abs(sub[:, 1]) < 10) & (sub[:, 2] > -1.3)]
            occ[f] = len(fwd); gate_ms[f] = 1000 * (time.perf_counter() - t)
            t = time.perf_counter()
            u, v, zz, _ = project(pts, M)
            k = np.where(fr == f)[0]
            if len(k):
                feats[k] = box_feats(u, v, zz, boxes[k]); has[k] = True
            fuse_ms[f] = 1000 * (time.perf_counter() - t)
        # expected point count ~ area / range^2 (fitted scale-free: report ratio to the sequence median)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        feats[:, 4] = np.where(feats[:, 1] > 0, area / np.maximum(feats[:, 1], 1) ** 2, 0)
        np.savez_compressed(out, feats=feats, has_scan=has, fuse_ms=fuse_ms, gate_ms=gate_ms, occ_cue=occ)
        print(model, s, F, f'fuse {np.median(fuse_ms):.1f} ms, gate {np.median(gate_ms):.2f} ms', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
