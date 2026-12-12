# P1 pre-registration: novelty-gated model-ladder inference on KITTI tracking

Written 2026-12-01, before any detection cache or result existed. The pass criteria below do not change after results are seen. Failures are reported, not tuned away.

## Data and models

- KITTI tracking, training split: 21 sequences (0000-0020), 8,008 left-camera frames at 10 Hz, with OXTS ego-motion. Licence CC BY-NC-SA 3.0. Raw data stays out of the repository.
- Split: sequences 0000-0010 for tuning (thresholds, weights) and 0011-0020 for testing. The same tests are then repeated with the roles swapped (fold B) as a robustness check.
- Model ladder (tiers): YOLOv8 n, s, m, l, x (COCO weights, ultralytics v8.2.0 release assets), imgsz 640, conf >= 0.05, no fine-tuning. L0 = reuse the last executed frame's detections.
- Evaluation: AP at IoU 0.5 for Car (COCO car) and Pedestrian (COCO person), pooled over test frames. Ground truth uses the KITTI "moderate" filter (box height >= 25 px, occlusion <= 1, truncation <= 0.3). Other ground-truth boxes (filtered cars/pedestrians, Van, Truck, Tram, Person_sitting, Cyclist, DontCare) are ignore regions: a detection that matches one is neither a true nor a false positive. mAP = mean of the two APs.
- Cost: measured single-thread CPU wall-clock per executed frame (ultralytics predict: preprocess + forward + NMS), minus the median PNG decode time, plus the measured gate cost on every frame for gated policies. FLOP fractions are reported too. Accelerator (NPU/GPU) energy, when shown, is modelled and labelled as such.

## Policies

- Fixed: one model on every frame.
- Uniform skip: one model every p frames, reuse in between.
- Static interleave: a large model every p frames, a small one in between (no content signal).
- Confidence cascade: the n model on every frame, escalate to a large model when the n output is uncertain.
- NAHI (pre-inference gate): novelty score from cheap signals (thumbnail change against the last executed frame, ego speed and yaw rate from OXTS, age since last execution, uncertainty and object count of the last executed result), mapped to tiers by thresholds tuned on the tuning split. Reuse age is capped at 4 frames.
- Random-tier control: the same per-frame tier fractions as NAHI, assigned at random (20 seeds).

## Tests (on the test split)

| Id | Hypothesis in sections/06 | Pass criterion |
| --- | --- | --- |
| T1 | H1, H7 | A NAHI configuration chosen on the tuning split with mean cost <= 40% of always-x retains >= 98% of always-x mAP on the test split. |
| T2 | H8 (content-adaptive beats fixed-rate) | At budgets of 25%, 40% and 60% of always-x cost, NAHI mAP minus the best content-blind policy (fixed, uniform skip, static interleave) at no greater cost is > 0, with the 95% sequence-bootstrap CI above 0, in at least 2 of the 3 budgets. |
| T3 | Content signal matters | NAHI beats the random-tier control with identical tier fractions (mean over seeds), 95% CI above 0, at the T1 configuration. |
| T4 | Novelty score validity | AUROC >= 0.70 of the novelty score for frames where reusing the previous frame's x detections misses at least one moderate object that fresh x finds. |
| T5 | H4 (tail latency) | At the T1 configuration, p99 per-frame latency is >= 30% below always-x p99. |
