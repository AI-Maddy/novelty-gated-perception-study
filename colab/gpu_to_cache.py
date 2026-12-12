"""Convert the Colab GPU profile (gpu_profile.npz/.json from gpu_profile.py) into
(1) a detection cache in the same layout as cache_detections.py (one npz per model and
sequence), so run_p1.py can replay the policies on GPU detections, and (2) a latency file
in the format of bench_latency.py with T4 per-model latency, energy, wake-up and FP16 numbers.

Usage: python gpu_to_cache.py PROFILE_DIR CPU_LATENCY.json OUT_CACHE OUT_LATENCY.json
Gate and propagation costs are taken from the CPU file (they run on the host CPU);
image decode is excluded on the GPU platform (decode_ms = 0).
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('profile'); ap.add_argument('cpu_latency'); ap.add_argument('cache'); ap.add_argument('out')
    a = ap.parse_args()
    z = np.load(os.path.join(a.profile, 'gpu_profile.npz'))
    env = json.load(open(os.path.join(a.profile, 'gpu_profile.json')))
    cpu = json.load(open(a.cpu_latency))
    seq = np.array([f.split('/')[-2] for f in z['frames']])
    idx = np.array([int(os.path.splitext(f.split('/')[-1])[0]) for f in z['frames']])
    for m in 'nsmlx':
        os.makedirs(os.path.join(a.cache, m), exist_ok=True)
        D, lat = z[f'det_{m}_fp32'], z[f'lat_{m}_fp32']
        for s in np.unique(seq):
            g = np.where(seq == s)[0]
            d = D[(D[:, 0] >= g[0]) & (D[:, 0] <= g[-1])]
            np.savez_compressed(os.path.join(a.cache, m, f'{s}.npz'),
                                boxes=d[:, 1:5].astype(np.float32), scores=d[:, 5].astype(np.float32),
                                classes=d[:, 6].astype(np.int16), frame=idx[d[:, 0].astype(int)].astype(np.int32),
                                ms=lat[g].astype(np.float32), nframes=len(g))
    out = {'platform': f"NVIDIA Tesla T4 (Colab, 70 W limit), PyTorch {env['torch']}, batch 1, imgsz 640, all {env['frames']:,} frames",
           'idle_w': env['idle_w_median'], 'decode_ms': 0.0, 'gate_ms': cpu['gate_ms'], 'cv_ms': cpu['cv_ms'],
           'model_ms': {}, 'model_p50': {}, 'model_p99': {}, 'energy_j_mean': {}, 'active_w': {}, 'wake_ms': {}, 'fp16': {}}
    for m in 'nsmlx':
        l, e = z[f'lat_{m}_fp32'], z[f'energy_j_{m}_fp32']
        out['model_ms'][m] = float(l.mean()); out['model_p50'][m] = float(np.median(l))
        out['model_p99'][m] = float(np.percentile(l, 99)); out['energy_j_mean'][m] = float(np.nanmean(e))
        out['active_w'][m] = env[f'summary_{m}_fp32']['active_w_mean']; out['wake_ms'][m] = env[f'wake_ms_{m}_fp32']
        if f'lat_{m}_fp16' in z.files:
            l16, e16 = z[f'lat_{m}_fp16'], z[f'energy_j_{m}_fp16']
            out['fp16'][m] = {'ms': float(l16.mean()), 'p99': float(np.percentile(l16, 99)), 'energy_j': float(np.nanmean(e16))}
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
