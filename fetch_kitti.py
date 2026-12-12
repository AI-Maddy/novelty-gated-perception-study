"""Fetch the KITTI tracking *training* split (left images, labels, OXTS, calibration,
Velodyne) from the public KITTI S3 mirror, pulling only the training/ members by HTTP range.

KITTI is licensed CC BY-NC-SA 3.0 (https://www.cvlibs.net/datasets/kitti/). By running this
script you accept that licence. Nothing from KITTI is stored in this repository.

Usage: python fetch_kitti.py data/kitti [--no-velodyne] [--workers 8]
Needs: pip install remotezip
"""
import argparse, os
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/'
ZIPS = ['data_tracking_label_2.zip', 'data_tracking_oxts.zip', 'data_tracking_calib.zip',
        'data_tracking_image_2.zip', 'data_tracking_velodyne.zip']


def fetch(url, out, workers):
    from remotezip import RemoteZip
    with RemoteZip(url) as z:
        names = [i.filename for i in z.infolist() if i.filename.startswith('training/') and not i.is_dir()]
    todo = [n for n in names if not os.path.exists(os.path.join(out, n))]
    print(f'{os.path.basename(url)}: {len(names)} files, {len(todo)} to fetch', flush=True)

    def grab(chunk):
        with RemoteZip(url) as z:
            for n in chunk:
                for _ in range(5):
                    try:
                        z.extract(n, out); break
                    except Exception as e:  # transient network errors
                        print('retry', n, e, flush=True)
    chunks = [todo[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(grab, chunks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--no-velodyne', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    for z in ZIPS:
        if a.no_velodyne and 'velodyne' in z:
            continue
        fetch(BASE + z, a.out, a.workers)


if __name__ == '__main__':
    main()
