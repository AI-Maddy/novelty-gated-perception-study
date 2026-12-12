"""Clean single-thread CPU latency of each ladder model, PNG decode, the novelty gate and
constant-velocity box propagation, on every 10th KITTI tracking frame, with nothing else running.
Usage: python bench_latency.py KITTI_ROOT WEIGHTS OUT.json"""
import glob, json, os, sys, time
import numpy as np, cv2, torch
from ultralytics import YOLO
torch.set_num_threads(1); cv2.setNumThreads(1)
root, wdir, out = sys.argv[1:4]
fr = sorted(glob.glob(os.path.join(root, 'training/image_02/*/*.png')))[::10]
imgs = [cv2.imread(f) for f in fr]
dec = []
for f in fr[:200]:
    t = time.perf_counter(); cv2.imread(f); dec.append(1000 * (time.perf_counter() - t))
gate, prev = [], None
for im in imgs:
    t = time.perf_counter()
    th = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (96, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    d = 0.0 if prev is None else float(np.abs(th - prev).mean()); prev = th
    z = (np.random.rand(7) - 0.5) @ np.random.rand(7)  # standardise + dot product of 7 features
    gate.append(1000 * (time.perf_counter() - t))
b1, b0 = np.random.rand(30, 4) * 600, np.random.rand(30, 4) * 600
cvt = []
for _ in range(2000):
    t = time.perf_counter()
    x1 = np.maximum(b1[:, None, 0], b0[None, :, 0]); y1 = np.maximum(b1[:, None, 1], b0[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b0[None, :, 2]); y2 = np.minimum(b1[:, None, 3], b0[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None); j = inter.argmax(1); b = b1 + (b1 - b0[j])
    cvt.append(1000 * (time.perf_counter() - t))
res = {'frames': len(fr), 'cpu': 'Intel Xeon @ 2.10GHz (cloud VM, 1 thread)', 'torch': torch.__version__,
       'decode_ms': float(np.median(dec)), 'gate_ms': float(np.median(gate)), 'cv_ms': float(np.median(cvt)),
       'model_ms': {}, 'model_p50': {}, 'model_p99': {}}
for m in 'nsmlx':
    y = YOLO(os.path.join(wdir, f'yolov8{m}.pt'))
    for _ in range(5): y.predict(imgs[0], imgsz=640, conf=0.05, verbose=False)
    v = []
    for im in imgs:
        t = time.perf_counter(); y.predict(im, imgsz=640, conf=0.05, verbose=False, classes=[0, 1, 2, 5, 7]); v.append(1000 * (time.perf_counter() - t))
    res['model_ms'][m] = float(np.mean(v)); res['model_p50'][m] = float(np.median(v)); res['model_p99'][m] = float(np.percentile(v, 99))
    print(m, res['model_ms'][m], flush=True)
json.dump(res, open(out, 'w'), indent=1); print(res)
