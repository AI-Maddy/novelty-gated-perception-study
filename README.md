# Novelty-gated perception on KITTI tracking: measurement code

Code, pre-registrations and result files for a measurement study of novelty-gated model-ladder
inference: a cheap gate decides, per camera frame, whether to reuse the last detections or to run
one of the YOLOv8 n/s/m/l/x detectors. Every policy (fixed model, uniform skip, static interleave,
confidence cascade, learned and a-priori novelty gates, and a random-tier control) is replayed
over cached detections of all 8,008 frames of the KITTI tracking training split, and scored with
measured per-model latency on a single CPU thread and on an NVIDIA T4 GPU (latency, NVML power,
idle power and wake-up latency).

The pass/fail criteria were written down before any result existed:
[`PREREGISTRATION_P1.md`](PREREGISTRATION_P1.md) (gating, tests T1-T5) and
[`PREREGISTRATION_P2.md`](PREREGISTRATION_P2.md) (agreement-gated camera-LiDAR fusion, tests F1-F4).
Failed tests are reported as failed. Analyses added after the pre-registration (Reducto-style filter,
person-triggered and risk-tiered gates, post-hoc tuning, edge skipping, oracle bound, Kalman reuse) are
exploratory and are kept in separate scripts and result files.

## Contents

| File | What it does |
| --- | --- |
| `fetch_kitti.py` | Pulls only the `training/` members of the KITTI tracking zips (images, labels, OXTS, calibration, Velodyne) by HTTP range. |
| `cache_detections.py` | Runs YOLOv8 n/s/m/l/x on every frame (conf >= 0.05; person, bicycle, car, bus, truck) and caches detections per model and sequence. |
| `extract_signals.py` | Grey 96x32 thumbnails and OXTS ego-motion per frame (inputs of the gate). |
| `bench_latency.py` | Single-thread CPU latency of each model, PNG decode, gate and box propagation. |
| `kitti_eval.py` | Ground truth with the KITTI moderate filter and ignore regions, greedy IoU-0.5 matching, pooled AP, policy replay with constant-velocity box propagation. |
| `run_p1.py` | Gating tests T1-T5 over 1,249 candidate policies, fold A (tune 0000-0010, test 0011-0020) or fold B (swapped), sequence bootstrap. |
| `diagnostics_p1.py` | Ladder accuracy on all sequences and reuse-miss rates by reuse age and ego speed (descriptive, not pre-registered). |
| `figs_p1.py` | Cost-accuracy (Pareto) figures. |
| `reducto_frames.py`, `run_reducto.py` | Reducto-style on-camera frame filter as an external baseline (exploratory, added after the pre-registered tests): pixel, area and edge differences with per-segment (kNN) or static thresholds, on both folds. |
| `run_person_gate.py` | Person-triggered escalation gate (exploratory): small model on every frame, large model only when the small one sees a pedestrian; budget comparison, equal-cost frontier and random-escalation control. |
| `run_risk_gate.py` | Risk-tiered multi-gate (exploratory): edge-density lane check, small model, escalation by object class, lane corridor and ego speed; all-object and in-lane (`--lane-metric`) scoring. |
| `run_tuned_gate.py` | Post-hoc search over 403 gate configurations; tuned on one half of the sequences, reported on the other (both directions) and in-sample. |
| `run_edge_skip.py` | Edge-only gate: skip an empty-looking-lane frame and the next one; threshold sweep with fixed models and the tuned rule set. |
| `run_oracle.py` | Ground-truth oracle bound for per-frame gating on the ladder. |
| `run_kalman_reuse.py` | Skip schedules with Kalman-tracker reuse, plain reuse and the two-frame shift. |
| `lidar_support.py`, `run_p2.py` | Camera-LiDAR agreement features and fusion tests F1-F4. |
| `colab/gpu_profile.ipynb`, `colab/gpu_profile.py` | One-click Colab T4 run: GPU latency (FP32/FP16), NVML energy per inference, idle power, wake-up latency, FP32 detections. |
| `colab/gpu_to_cache.py` | Turns the Colab output into a detection cache and a latency file, so `run_p1.py` can be rerun with GPU costs. |
| `results/` | All reported numbers (aggregates only; see below). |

## Results files

- `results/cpu_latency.json`, `results/gpu_t4_latency.json`: per-model latency (mean, p50, p99), gate and propagation cost; T4 energy, active and idle power, wake-up latency, FP16.
- `results/p1_fold{A,B}.json`: tests T1-T5, ablations and the tune/test accuracy and cost of every candidate policy (CPU costs).
- `results/gpu_t4/p1_fold{A,B}.json`: the same, replayed on the T4 detections with T4 costs.
- `results/p1_diagnostics.json`: ladder table and reuse-miss rates.
- `results/reducto_fold{A,B}.json`, `results/gpu_t4/reducto_fold{A,B}.json`: Reducto-style filter, CPU and T4 costs.
- `results/p2_s_fold{A,B}.json`: fusion tests F1-F4 (YOLOv8s camera branch).

## Reproduce

```bash
pip install -r requirements.txt
python fetch_kitti.py data/kitti                      # --no-velodyne if you only need the gating study
mkdir -p weights && for m in n s m l x; do
  curl -sfL -o weights/yolov8$m.pt https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8$m.pt; done

THREADS=1 python cache_detections.py data/kitti cache  # one CPU thread; a few hours for all five models
python extract_signals.py data/kitti cache/signals.npz
python bench_latency.py data/kitti weights results/cpu_latency.json
python run_p1.py data/kitti cache cache/signals.npz results/cpu_latency.json results --fold A   # and --fold B
python diagnostics_p1.py data/kitti cache cache/signals.npz results/cpu_latency.json results/p1_diagnostics.json figs
python figs_p1.py results figs
python reducto_frames.py data/kitti cache/reducto_frames.npz
python run_reducto.py data/kitti cache cache/reducto_frames.npz results/cpu_latency.json results/p1_foldA.json results --fold A   # and B
python run_person_gate.py data/kitti cache results/cpu_latency.json results/p1_foldA.json results --fold A   # and B
python run_risk_gate.py data/kitti cache cache/signals.npz cache/reducto_frames.npz results/cpu_latency.json results/p1_foldA.json results --fold A [--lane-metric]   # and B
python run_tuned_gate.py data/kitti cache cache/signals.npz cache/reducto_frames.npz results/cpu_latency.json results --n 400
python run_edge_skip.py data/kitti cache cache/signals.npz cache/reducto_frames.npz results/cpu_latency.json results
python run_oracle.py data/kitti cache results/cpu_latency.json x x results/oracle.json
python run_kalman_reuse.py data/kitti cache results/kalman_reuse.json
python lidar_support.py data/kitti cache s
python run_p2.py data/kitti cache results --model s --fold A                                    # and --fold B
```

GPU: run `colab/gpu_profile.ipynb` on a Colab T4, unzip the downloaded `gpu_profile.zip` into `gpu_out/`, then

```bash
python colab/gpu_to_cache.py gpu_out results/cpu_latency.json cache_gpu results/gpu_t4_latency.json
python run_p1.py data/kitti cache_gpu cache/signals.npz results/gpu_t4_latency.json results/gpu_t4 --fold A   # and --fold B
```

Run one torch process at a time with `THREADS=1` for clean latency numbers; parallel processes on a
small VM distort the measurements.

## Data and licences

KITTI (Geiger et al., CVPR 2012 / IJRR 2013) is licensed CC BY-NC-SA 3.0. No KITTI images, labels,
point clouds or per-frame detections are included here; the result files hold only aggregate
metrics. YOLOv8 weights are fetched from the Ultralytics release (AGPL-3.0). The code in this
repository is MIT-licensed.
