"""Run the YOLOv8 n/s/m/l/x ladder on every KITTI tracking training frame and cache
detections, per-frame CPU latency and cheap image statistics.

Output per sequence: cache/<model>/<seq>.npz with
  boxes (K,4) xyxy, scores (K,), classes (K,), frame (K,)  -- detections with conf>=0.05
  ms (F,)  measured wall-clock inference time per frame (preprocess+forward+NMS)
Usage: python cache_detections.py KITTI_ROOT CACHE_DIR --models n s m l x [--seqs 0000 0001]
Resumable: finished sequences are skipped.
"""
import argparse, os, time, glob
import numpy as np

KEEP = {0: 'person', 1: 'bicycle', 2: 'car', 5: 'bus', 7: 'truck'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('cache')
    ap.add_argument('--models', nargs='+', default=list('nsmlx'))
    ap.add_argument('--seqs', nargs='*')
    ap.add_argument('--weights', default='weights')
    ap.add_argument('--imgsz', type=int, default=640)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(int(os.environ.get('THREADS', '4')))
    seqs = a.seqs or sorted(os.listdir(os.path.join(a.root, 'training/image_02')))
    for m in a.models:
        model = YOLO(os.path.join(a.weights, f'yolov8{m}.pt'))
        os.makedirs(os.path.join(a.cache, m), exist_ok=True)
        for s in seqs:
            out = os.path.join(a.cache, m, f'{s}.npz')
            if os.path.exists(out):
                continue
            frames = sorted(glob.glob(os.path.join(a.root, 'training/image_02', s, '*.png')))
            B, S, C, Fi, ms = [], [], [], [], []
            model.predict(frames[0], imgsz=a.imgsz, conf=0.05, verbose=False)  # warm-up
            for i, f in enumerate(frames):
                t = time.perf_counter()
                r = model.predict(f, imgsz=a.imgsz, conf=0.05, verbose=False,
                                  classes=list(KEEP))[0]
                ms.append(1000 * (time.perf_counter() - t))
                b = r.boxes
                B.append(b.xyxy.numpy()); S.append(b.conf.numpy()); C.append(b.cls.numpy())
                Fi.append(np.full(len(b), i))
            tmp = out + '.tmp.npz'
            np.savez_compressed(tmp, boxes=np.concatenate(B).astype(np.float32),
                                scores=np.concatenate(S).astype(np.float32),
                                classes=np.concatenate(C).astype(np.int16),
                                frame=np.concatenate(Fi).astype(np.int32),
                                ms=np.array(ms, np.float32), nframes=len(frames))
            os.replace(tmp, out)
            print(m, s, len(frames), f'{np.median(ms):.0f} ms', flush=True)

if __name__ == '__main__':
    main()
