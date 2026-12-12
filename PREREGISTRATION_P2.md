# P2 pre-registration: agreement-gated camera-LiDAR fusion on KITTI tracking

Written 2026-12-01, before any LiDAR feature or fusion result existed. Criteria do not change after results are seen.

## Setup

- KITTI tracking training split, 21 sequences; camera detections from the P1 cache (YOLOv8 s as the camera branch, YOLOv8 x reported for reference); Velodyne HDL-64 scans of the same frames (8,004 of 8,008 frames have a scan) with the published calibration.
- Same tuning/test split and AP protocol as P1 (AP at IoU 0.5, Car and Pedestrian, KITTI moderate filter, ignore regions).
- **Fusion (late, box-level):** project the scan into the image; for each camera box compute LiDAR support (points inside the box, depth spread of the nearest depth cluster, expected point count for that range and box size). A logistic re-scorer fitted on the tuning split maps (camera confidence, support features) to a fused confidence. This is the "expensive" path; its cost (projection + per-box statistics) is measured on the CPU.
- **Agreement gate:** fusion runs only when a cheap cue says the camera may be wrong: share of camera boxes in the ambiguous confidence band, or a coarse LiDAR occupancy disagreement (points in the ground-removed forward volume vs. number of camera boxes) computed on a 1/16 subsample of the scan. Thresholds set on the tuning split.

## Tests (test split)

| Id | Hypothesis (sections/06 H2) | Pass criterion |
| --- | --- | --- |
| F1 | Fusion adds value at all | Always-fusion mAP minus camera-only mAP > 0, 95% sequence-bootstrap CI above 0. |
| F2 | H2: most fusion is unnecessary | The gated policy runs fusion on <= 30% of frames and keeps >= 90% of the always-fusion mAP gain over camera-only. |
| F3 | Agreement is the right signal | At the same fusion rate, the agreement gate keeps more of the gain than random frame selection (20 seeds), CI above 0. |
| F4 | Cost | Gated fusion's mean per-frame CPU cost (gate + fusion when run) is <= 40% of always-fusion's. |
