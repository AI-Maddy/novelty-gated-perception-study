"""GPU latency and measured board power for the YOLOv8 n/s/m/l/x ladder on every
KITTI tracking training frame (P1, second measured platform).

Measures per frame and per model: wall-clock latency (preprocess+forward+NMS, CUDA
synchronised) in FP32 and FP16, and GPU board power sampled through NVML every 10 ms,
from which energy per inference is integrated. Also measures idle power and the
"wake-up" latency of an inference that follows an idle gap (what a gated pipeline sees).

Usage: python gpu_profile.py KITTI_ROOT WEIGHTS_DIR OUT_DIR [--max-frames N]
Writes OUT_DIR/gpu_profile.npz and OUT_DIR/gpu_profile.json (environment + summary).
"""
import argparse, glob, json, os, platform, threading, time
import numpy as np


class PowerSampler:
    """Background NVML sampler: (t, watts) every `period` s. No-op without NVML."""
    def __init__(self, period=0.01):
        self.period, self.t, self.w, self.ok = period, [], [], False
        try:
            import pynvml
            pynvml.nvmlInit(); self.h = pynvml.nvmlDeviceGetHandleByIndex(0); self.nv = pynvml; self.ok = True
        except Exception as e:
            print('NVML unavailable:', e)
    def _run(self):
        while not self.stop:
            self.t.append(time.perf_counter()); self.w.append(self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000)
            time.sleep(self.period)
    def start(self):
        self.stop = False
        if self.ok: self.th = threading.Thread(target=self._run, daemon=True); self.th.start()
    def end(self):
        self.stop = True
        if self.ok: self.th.join()
        return np.array(self.t), np.array(self.w)


def energy(ts, ws, t0, t1):
    """Integrate sampled power over [t0, t1] (J); nearest-sample hold."""
    if len(ts) == 0: return np.nan
    m = (ts >= t0) & (ts <= t1)
    p = ws[m].mean() if m.any() else ws[np.argmin(np.abs(ts - (t0 + t1) / 2))]
    return float(p * (t1 - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('weights'); ap.add_argument('out')
    ap.add_argument('--max-frames', type=int, default=0)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    import cv2
    dev = 0 if torch.cuda.is_available() else 'cpu'
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    frames = sorted(glob.glob(os.path.join(a.root, 'training/image_02/*/*.png')))
    if a.max_frames: frames = frames[:a.max_frames]
    imgs = None  # decode once per model pass (decode time excluded from latency)
    os.makedirs(a.out, exist_ok=True)
    res, env = {}, {'gpu': torch.cuda.get_device_name(0) if dev == 0 else 'none',
                    'torch': torch.__version__, 'cpu': platform.processor(), 'frames': len(frames)}
    ps = PowerSampler()
    # idle power
    ps.start(); time.sleep(20); ts, ws = ps.end()
    env['idle_w_median'] = float(np.median(ws)) if len(ws) else None
    print('idle W', env['idle_w_median'], flush=True)
    for m in 'nsmlx':
        model = YOLO(os.path.join(a.weights, f'yolov8{m}.pt'))
        for half in (False, True):
            if half and dev == 'cpu': continue
            key = f'{m}_{"fp16" if half else "fp32"}'
            img0 = cv2.imread(frames[0])
            for _ in range(20): model.predict(img0, imgsz=640, conf=0.05, half=half, device=dev, verbose=False)
            lat, t0s, t1s = np.zeros(len(frames), np.float32), np.zeros(len(frames)), np.zeros(len(frames))
            ps.t, ps.w = [], []; ps.start(); D = []
            for i, f in enumerate(frames):
                img = cv2.imread(f)
                sync(); t0 = time.perf_counter()
                r = model.predict(img, imgsz=640, conf=0.05, half=half, device=dev, verbose=False,
                                  classes=[0, 1, 2, 5, 7])[0]
                sync(); t1 = time.perf_counter()
                lat[i], t0s[i], t1s[i] = 1000 * (t1 - t0), t0, t1
                if not half:  # keep FP32 detections (cross-check against the CPU cache)
                    b = r.boxes.cpu()
                    D.append(np.column_stack([np.full(len(b), i), b.xyxy.numpy(), b.conf.numpy(), b.cls.numpy()]))
            ts, ws = ps.end()
            e = np.array([energy(ts, ws, t0s[i], t1s[i]) for i in range(len(frames))], np.float32)
            res[f'lat_{key}'] = lat; res[f'energy_j_{key}'] = e
            if D: res[f'det_{key}'] = np.concatenate(D).astype(np.float32)  # frame, x1, y1, x2, y2, conf, cls
            # wake-up latency after idle gaps (gated pipelines idle between executions)
            wake = {}
            for gap in (0, 0.1, 0.2, 0.5, 1.0, 2.0):
                v = []
                for k in range(15):
                    time.sleep(gap); sync(); t0 = time.perf_counter()
                    model.predict(img0, imgsz=640, conf=0.05, half=half, device=dev, verbose=False)
                    sync(); v.append(1000 * (time.perf_counter() - t0))
                wake[str(gap)] = float(np.median(v))
            env[f'wake_ms_{key}'] = wake
            env[f'summary_{key}'] = {'lat_ms_median': float(np.median(lat)), 'lat_ms_p99': float(np.percentile(lat, 99)),
                                     'energy_j_median': float(np.nanmedian(e)),
                                     'active_w_mean': float(np.mean(ws)) if len(ws) else None}
            print(key, env[f'summary_{key}'], 'wake', wake, flush=True)
        del model
        if dev == 0: torch.cuda.empty_cache()
    np.savez_compressed(os.path.join(a.out, 'gpu_profile.npz'), frames=np.array([os.path.relpath(f, a.root) for f in frames]), **res)
    json.dump(env, open(os.path.join(a.out, 'gpu_profile.json'), 'w'), indent=1)
    print('done')

if __name__ == '__main__':
    main()
