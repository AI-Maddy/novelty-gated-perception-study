"""Low-resolution grey frames for the Reducto-style filter baseline (exploratory, not pre-registered).

Reducto (Li et al., SIGCOMM 2020) filters frames on the camera with cheap low-level feature
differences (pixel, area, edge). This script stores every KITTI tracking frame as a grey image at
1/4 resolution (about 310x94), which is what the filter differences, and times the per-frame
difference computation of each feature on one CPU thread so the filter is charged a measured cost.

Usage: python reducto_frames.py KITTI_ROOT OUT.npz
"""
import glob, os, sys, time
import numpy as np
import cv2

cv2.setNumThreads(1)
SCALE = 4


def load(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(g, (g.shape[1] // SCALE, g.shape[0] // SCALE), interpolation=cv2.INTER_AREA)


def main(root, out):
    seqs = sorted(os.listdir(os.path.join(root, 'training/image_02')))
    frames, seq_of = [], []
    shape = None
    for s in seqs:
        for f in sorted(glob.glob(os.path.join(root, 'training/image_02', s, '*.png'))):
            g = load(f)
            shape = shape or g.shape
            if g.shape != shape:  # KITTI sequences differ by a few pixels; pad/crop to a common size
                h, w = shape; g2 = np.zeros(shape, np.uint8); g2[:min(h, g.shape[0]), :min(w, g.shape[1])] = g[:h, :w]; g = g2
            frames.append(g); seq_of.append(int(s))
    frames = np.stack(frames)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_reducto import FEATURES, prep
    timing = {}
    for name in FEATURES:
        ms = []
        for i in range(1, 801):
            t = time.perf_counter()
            a, b = prep(name, frames[i * 10 - 1]), prep(name, frames[i * 10])  # both sides, as on a camera
            FEATURES[name](a, b)
            ms.append(1000 * (time.perf_counter() - t))
        timing[name] = float(np.mean(ms))
    np.savez_compressed(out, frames=frames, seq=np.array(seq_of, np.int16),
                        feat_ms=np.array([timing[k] for k in FEATURES], np.float32), feat_names=np.array(list(FEATURES)))
    print(frames.shape, 'feature ms', timing)


if __name__ == '__main__':
    main(*sys.argv[1:3])
