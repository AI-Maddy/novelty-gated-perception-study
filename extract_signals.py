"""Cheap per-frame signals for the novelty gate: grey thumbnails (for temporal
change against the last executed frame) and OXTS ego-motion. Also times the
thumbnail path so the gate cost is measured, not assumed.
Usage: python extract_signals.py KITTI_ROOT OUT.npz
"""
import sys, os, glob, time
import numpy as np
from PIL import Image

TW, TH = 96, 32

def thumb(path):
    im = Image.open(path).convert('L')
    im.draft('L', (TW * 4, TH * 4))
    return np.asarray(im.resize((TW, TH), Image.BILINEAR), dtype=np.float32) / 255.0

def main(root, out):
    seqs = sorted(os.listdir(os.path.join(root, 'training/image_02')))
    thumbs, oxts, seq_of, ms = [], [], [], []
    for s in seqs:
        fr = sorted(glob.glob(os.path.join(root, 'training/image_02', s, '*.png')))
        ox = np.loadtxt(os.path.join(root, 'training/oxts', f'{s}.txt'))
        assert len(ox) >= len(fr), (s, len(ox), len(fr))
        for i, f in enumerate(fr):
            t = time.perf_counter(); th = thumb(f); ms.append(1000 * (time.perf_counter() - t))
            thumbs.append(th)
            # OXTS cols: 8 vf (forward m/s), 9 vl, 19 wz yaw rate (rad/s), 14 af accel fwd
            oxts.append([ox[i, 8], ox[i, 9], ox[i, 19], ox[i, 14]])
            seq_of.append(int(s))
    np.savez_compressed(out, thumbs=np.array(thumbs, np.float16), oxts=np.array(oxts, np.float32),
                        seq=np.array(seq_of, np.int16), thumb_ms=np.array(ms, np.float32))
    print(len(seq_of), 'frames; thumb ms median', np.median(ms))

if __name__ == '__main__':
    main(*sys.argv[1:])
